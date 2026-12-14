import Foundation

let service = URL(string: "https://dock-check-6obyxaboxa-pd.a.run.app/")!
precondition(DockLinks.live == service)
precondition(DockLinks.replay.absoluteString == service.absoluteString + "?replay=1&station=7002")
precondition(DockLinks.inApp(DockLinks.replay))
precondition(DockLinks.inApp(service.appendingPathComponent("station/7002")))
precondition(!DockLinks.inApp(URL(string: "http://dock-check-6obyxaboxa-pd.a.run.app/")!))
precondition(!DockLinks.inApp(URL(string: "https://dock-check-6obyxaboxa-pd.a.run.app:444/")!))
precondition(!DockLinks.inApp(URL(string: "https://www.google.com/maps/dir/?api=1")!))
precondition(DockLinks.isReplay(DockLinks.replay))
precondition(!DockLinks.isReplay(DockLinks.live))
print("Dock Check navigation checks passed.")
