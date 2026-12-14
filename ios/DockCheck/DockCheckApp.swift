import SwiftUI
import WebKit

@main
struct DockCheckApp: App {
    var body: some Scene {
        WindowGroup { DockScreen() }
    }
}

private struct DockScreen: View {
    @StateObject private var browser = StationBrowser()
    @Environment(\.scenePhase) private var phase
    @State private var backgrounded: Date?

    var body: some View {
        ZStack {
            StationMap(browser: browser)
            if browser.failed {
                VStack(spacing: 16) {
                    Image(systemName: "wifi.exclamationmark").font(.largeTitle)
                    Text("Can't reach Dock Check").font(.headline)
                    Text("Check your internet connection and try again.")
                        .multilineTextAlignment(.center)
                    Button("Try again") { browser.refresh() }.buttonStyle(.borderedProminent)
                }
                .padding(28)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color(uiColor: .systemBackground))
            }
            if browser.loading {
                ProgressView("Loading stations…")
                    .padding().background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
            }
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            HStack(spacing: 0) {
                control("Live map", "map.fill", active: !browser.replay) {
                    browser.open(DockLinks.live)
                }
                control("Replay", "clock.arrow.circlepath", active: browser.replay) {
                    browser.open(DockLinks.replay)
                }
                control("Refresh", "arrow.clockwise") { browser.refresh() }
            }
            .background(.bar)
        }
        .tint(Color(red: 0.05, green: 0.48, blue: 0.42))
        .onChange(of: phase) { value in
            if value == .background { backgrounded = Date() }
            if value == .active, let last = backgrounded {
                backgrounded = nil
                if !browser.replay && Date().timeIntervalSince(last) >= 720 { browser.refresh() }
            }
        }
    }

    private func control(_ title: String, _ symbol: String, active: Bool = false,
                         action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 3) {
                Image(systemName: symbol).font(.title3)
                Text(title).font(.caption).fontWeight(.medium)
            }
            .frame(maxWidth: .infinity, minHeight: 54).contentShape(Rectangle())
        }
        .foregroundStyle(active ? Color.accentColor : Color.secondary)
        .accessibilityAddTraits(active ? .isSelected : [])
    }
}

private struct StationMap: UIViewRepresentable {
    let browser: StationBrowser

    func makeUIView(context: Context) -> WKWebView {
        browser.web.load(URLRequest(url: DockLinks.live, timeoutInterval: 25))
        return browser.web
    }

    func updateUIView(_ view: WKWebView, context: Context) {}
}

@MainActor
private final class StationBrowser: NSObject, ObservableObject, WKNavigationDelegate {
    let web = WKWebView()
    @Published var replay = false
    @Published var loading = true
    @Published var failed = false
    private var destination = DockLinks.live

    override init() {
        super.init()
        web.navigationDelegate = self
        web.scrollView.contentInsetAdjustmentBehavior = .never
    }

    func open(_ url: URL) {
        destination = url
        replay = DockLinks.isReplay(url)
        failed = false
        loading = true
        web.load(URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 25))
    }

    func refresh() {
        if !failed, let url = web.url, DockLinks.inApp(url) {
            open(url)
        } else {
            open(destination)
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url else { decisionHandler(.cancel); return }
        if DockLinks.inApp(url) {
            decisionHandler(.allow)
        } else {
            decisionHandler(.cancel)
            // Directions use target="_blank". Keep the current destination in Dock Check.
            if action.navigationType == .linkActivated && url.scheme == "https" {
                UIApplication.shared.open(url)
            }
        }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        loading = false
        if let url = webView.url, DockLinks.inApp(url) {
            destination = url
            replay = DockLinks.isReplay(url)
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        handle(error)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                 withError error: Error) {
        handle(error)
    }

    private func handle(_ error: Error) {
        if (error as NSError).code == NSURLErrorCancelled { return }
        loading = false
        failed = true
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        loading = false
        failed = true
    }
}
