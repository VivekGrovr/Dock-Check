import Foundation

enum DockLinks {
    static let live = URL(string: "https://dock-check-6obyxaboxa-pd.a.run.app/")!
    static let replay = URL(string: "?replay=1&station=7002", relativeTo: live)!.absoluteURL

    static func inApp(_ url: URL) -> Bool {
        url.scheme?.lowercased() == "https" && url.host?.lowercased() == live.host
            && (url.port ?? 443) == 443
    }

    static func isReplay(_ url: URL) -> Bool {
        URLComponents(url: url, resolvingAgainstBaseURL: true)?.queryItems?.contains {
            $0.name == "replay" && $0.value == "1"
        } ?? false
    }
}
