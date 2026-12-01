//
// HermesAPIClient.swift
//
// WebSocket client for communicating with Hermes Agent's voice endpoint.
// Handles bidirectional audio streaming: sends captured audio from glasses,
// receives STT transcripts, agent text responses, and TTS audio.
//

import Foundation
import os
import Security

/// WebSocket-based client for Hermes Agent voice API
final class HermesAPIClient: NSObject, URLSessionTaskDelegate {
    // MARK: - Callbacks

    var onTranscript: ((String) -> Void)?
    /// (text, bridgeWillSendAudio) - when the second value is false, the
    /// app speaks the text itself with on-device TTS
    var onResponse: ((String, Bool) -> Void)?
    var onAudioResponse: ((Data) -> Void)?
    var onPlaybackComplete: (() -> Void)?
    var onError: ((String) -> Void)?
    /// Called when the WebSocket disconnects
    var onDisconnected: (() -> Void)?
    /// Bridge asks the app to take a photo with the glasses
    var onCapturePhotoRequested: (() -> Void)?
    /// Bridge confirmed the conversation was reset
    var onSessionReset: (() -> Void)?

    // MARK: - Private

    private let endpoint: String
    private var webSocket: URLSessionWebSocketTask?
    private var session: URLSession?
    /// Behind a lock because the receive loop clears it from a background
    /// executor while the view model reads it on the main actor to decide
    /// whether an utterance can be sent. A plain `Bool` was a data race; an
    /// actor hop would have made `disconnect()` land after callers had
    /// already read the stale value.
    private let connectedFlag = OSAllocatedUnfairLock(initialState: false)
    var isConnected: Bool { connectedFlag.withLock { $0 } }
    private var receiveTask: Task<Void, Never>?
    private var isFinalized: Bool = false
    /// TTS audio accumulated between audio_start and audio_end
    private var ttsBuffer = Data()

    init(endpoint: String) {
        self.endpoint = endpoint
        super.init()
    }

    private static func bridgeURL(_ endpoint: String) -> URL? {
        guard let parts = URLComponents(string: endpoint.trimmingCharacters(in: .whitespacesAndNewlines)),
              parts.scheme?.lowercased() == "wss", let host = parts.host, !host.isEmpty,
              parts.user == nil, parts.password == nil, parts.query == nil, parts.fragment == nil,
              parts.percentEncodedPath == "/voice" else { return nil }
        return parts.url
    }

    private static func credentialQuery(for url: URL) -> [String: Any] {
        let authority = "\(url.host?.lowercased() ?? ""):\(url.port ?? 443)"
        return [kSecClass as String: kSecClassGenericPassword,
                kSecAttrService as String: "HermesGlasses.WearableBridge",
                kSecAttrAccount as String: authority]
    }

    static func saveBridgeToken(_ raw: String, for endpoint: String) -> Bool {
        guard let url = bridgeURL(endpoint) else { return false }
        let token = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
        guard (32...128).contains(token.utf8.count),
              token.unicodeScalars.allSatisfy({ allowed.contains($0) }) else { return false }
        let query = credentialQuery(for: url)
        let data = Data(token.utf8)
        let status = SecItemUpdate(query as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        if status == errSecSuccess { return true }
        guard status == errSecItemNotFound else { return false }
        var item = query
        item[kSecValueData as String] = data
        item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
    }

    private static func bridgeToken(for url: URL) -> String? {
        var query = credentialQuery(for: url)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    // Never forward credentials to a redirect target.
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    // MARK: - Public API

    /// Connect to the Hermes bridge and wait for its welcome message.
    /// Returns true once the bridge has confirmed the connection.
    @discardableResult
    func connect() async -> Bool {
        guard let url = Self.bridgeURL(endpoint) else {
            await reportError("Use a private secure bridge URL ending in /voice (wss://).")
            return false
        }
        guard let token = Self.bridgeToken(for: url) else {
            await reportError("Save this bridge’s access token in Assistant settings.")
            return false
        }
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 10
        let urlSession = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        session = urlSession

        var request = URLRequest(url: url)
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        let ws = urlSession.webSocketTask(with: request)
        webSocket = ws
        ws.resume()

        do {
            // The bridge sends {"type":"welcome"} immediately on connect
            let first = try await ws.receive()
            guard case let .string(rawWelcome) = first,
                  let message = try JSONSerialization.jsonObject(with: Data(rawWelcome.utf8)) as? [String: Any],
                  message["type"] as? String == "welcome" else {
                await reportError("The bridge did not authenticate this connection.")
                disconnect()
                return false
            }
            setConnected(true)

            receiveTask = Task { [weak self] in
                await self?.receiveLoop()
            }
            return true
        } catch {
            await reportError("Could not connect to the private Hermes bridge.")
            disconnect()
            return false
        }
    }

    /// Disconnect from Hermes
    func disconnect() {
        receiveTask?.cancel()
        receiveTask = nil
        webSocket?.cancel(with: .normalClosure, reason: nil)
        webSocket = nil
        session?.invalidateAndCancel()
        session = nil
        setConnected(false)
        isFinalized = false
        Task { @MainActor in
            onDisconnected?()
        }
    }

    func sendAudioChunk(_ data: Data) {
        guard isConnected, let ws = webSocket, !isFinalized else { return }

        ws.send(.data(data)) { [weak self] error in
            if let error {
                Task { @MainActor in
                    self?.onError?("Send error: \(error.localizedDescription)")
                }
            }
        }
    }

    /// Send a diagnostic message that the bridge prints to its log
    func sendDebug(_ message: String) {
        guard isConnected, let ws = webSocket else { return }
        let payload: [String: String] = ["type": "debug", "msg": message]
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let text = String(data: data, encoding: .utf8) else { return }
        ws.send(.string(text)) { _ in }
    }

    /// Ask the bridge to forget the conversation (same-day memory reset)
    func sendNewSession() {
        guard isConnected, let ws = webSocket else { return }
        ws.send(.string(#"{"type":"new_session"}"#)) { _ in }
    }

    /// Send an on-device-transcribed query. bridgeTTS asks the bridge to
    /// synthesize the reply voice (edge-tts); false = app speaks locally.
    func sendQuery(_ text: String, bridgeTTS: Bool) {
        guard isConnected, let ws = webSocket else { return }
        let payload: [String: Any] = ["type": "query", "text": text,
                                      "tts": bridgeTTS]
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let json = String(data: data, encoding: .utf8) else { return }
        ws.send(.string(json)) { [weak self] error in
            if let error {
                Task { @MainActor in
                    self?.onError?("Query send error: \(error.localizedDescription)")
                }
            }
        }
    }

    /// Send a captured JPEG as base64 JSON (binary frames are mic audio only)
    func sendPhoto(_ data: Data) {
        guard isConnected, let ws = webSocket else { return }
        let payload: [String: String] = [
            "type": "photo",
            "data": data.base64EncodedString(),
        ]
        guard let json = try? JSONSerialization.data(withJSONObject: payload),
              let text = String(data: json, encoding: .utf8) else { return }
        ws.send(.string(text)) { [weak self] error in
            if let error {
                Task { @MainActor in
                    self?.onError?("Photo send error: \(error.localizedDescription)")
                }
            }
        }
    }

    func sendPhotoError(_ message: String) {
        guard isConnected, let ws = webSocket else { return }
        let payload: [String: String] = ["type": "photo_error", "message": message]
        guard let json = try? JSONSerialization.data(withJSONObject: payload),
              let text = String(data: json, encoding: .utf8) else { return }
        ws.send(.string(text)) { _ in }
    }

    func finalizeAudio() async {
        guard isConnected, let ws = webSocket, !isFinalized else { return }
        isFinalized = true

        let endMarker = #"{"type":"end_of_audio"}"#
        ws.send(.string(endMarker)) { [weak self] error in
            if let error {
                Task { @MainActor in
                    self?.onError?("Finalize error: \(error.localizedDescription)")
                }
            }
        }
    }

    // MARK: - Private

    private func setConnected(_ value: Bool) {
        connectedFlag.withLock { $0 = value }
    }

    private func receiveLoop() async {
        guard let ws = webSocket else { return }

        while !Task.isCancelled, ws.closeCode == .invalid {
            do {
                let message = try await ws.receive()
                await handleMessage(message)
            } catch {
                setConnected(false)
                if !Task.isCancelled {
                    await reportError("Connection lost: \(error.localizedDescription)")
                    await MainActor.run { [weak self] in
                        self?.onDisconnected?()
                    }
                }
                break
            }
        }
    }

    private func handleMessage(_ message: URLSessionWebSocketTask.Message) async {
        switch message {
        case .string(let text):
            await handleTextMessage(text)
        case .data(let data):
            // Binary from the bridge is a TTS chunk; play only when complete
            ttsBuffer.append(data)
        @unknown default:
            break
        }
    }

    private func handleTextMessage(_ text: String) async {
        guard let data = text.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = json["type"] as? String else {
            return
        }

        await MainActor.run { [weak self] in
            switch type {
            case "welcome":
                break
            case "transcript":
                if let transcript = json["text"] as? String {
                    self?.onTranscript?(transcript)
                }
            case "response":
                if let response = json["text"] as? String {
                    // Absent "tts" field = old bridge that always streams
                    // audio afterwards
                    let bridgeAudio = (json["tts"] as? Bool) ?? true
                    self?.onResponse?(response, bridgeAudio)
                }
            case "audio_start":
                self?.ttsBuffer.removeAll()
            case "audio_end":
                if let self, !self.ttsBuffer.isEmpty {
                    let audio = self.ttsBuffer
                    self.ttsBuffer.removeAll()
                    self.onAudioResponse?(audio)
                } else {
                    self?.onPlaybackComplete?()
                }
                self?.isFinalized = false
            case "error":
                if let msg = json["message"] as? String {
                    self?.onError?("Hermes: \(msg)")
                }
            case "capture_photo":
                self?.onCapturePhotoRequested?()
            case "session_reset":
                self?.onSessionReset?()
            default:
                break
            }
        }
    }

    private func reportError(_ message: String) async {
        await MainActor.run { [weak self] in
            self?.onError?(message)
        }
    }
}
