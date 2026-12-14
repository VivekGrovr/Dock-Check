# Dock Check for iPhone

## Use it immediately

Open [Dock Check](https://dock-check-6obyxaboxa-pd.a.run.app/) in Safari. Tap **Share → Add to Home Screen**, turn on **Open as Web App** if shown and tap **Add**. You can add [St. George replay](https://dock-check-6obyxaboxa-pd.a.run.app/?replay=1&station=7002) separately for the classroom demo.

## Run the SwiftUI app

The Xcode project targets iOS 16 or newer. The map and forecasts load from the same public Cloud Run service as the Android client. Both modes require internet access.

1. On a Mac with Xcode, open `DockCheck.xcodeproj` and select the DockCheck scheme.
2. Choose an iPhone Simulator and press Run, or connect an iPhone. For a physical phone, sign in to Xcode, select the app target, open Signing & Capabilities and choose your team. If the bundle identifier is unavailable, change it to a unique identifier for your team.
3. Select your phone and press Run. Follow any device prompts to enable Developer Mode or trust the developer. A personal team may require periodic reprovisioning.

**Live map** opens station search. Location permission is optional. **Replay** opens station 7002 in the historical case study. Check the 24-minute warning and look for Bloor St W / Huron St, 181 m away. **Refresh** reloads the current destination. Directions open outside Dock Check.

Pull requests that change the iPhone project run navigation checks, build it on macOS and launch it in Simulator. This workflow does not sign or distribute an iPhone release.

[Apple Home Screen instructions](https://support.apple.com/guide/iphone/open-as-web-app-iphea86e5236/ios) · [Apple signing and team options](https://developer.apple.com/support/compare-memberships/)
