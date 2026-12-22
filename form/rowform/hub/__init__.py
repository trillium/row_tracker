LOCAL_PORT = 8767  # loopback only
TLS_PORT = 8766  # the tailnet address only, with a `tailscale cert` certificate
BRIDGE_FEED = "ws://127.0.0.1:8765/obs/ws"
# The bridge's tailnet-only verdict endpoint. Never 127.0.0.1:8765: on m1studio1 another local service
# listens there, and a connection to that address reaches it instead of the bridge.
CAMERA_URL = "http://studio.hippo-tilapia.ts.net:8765/api/form/camera"
