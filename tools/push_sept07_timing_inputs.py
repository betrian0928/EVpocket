"""Copy only derived benchmark inputs beside the two original recordings."""
import pathlib
import subprocess
ROOT=pathlib.Path(__file__).resolve().parents[1]
ADB="adb"
for session in ("20260907_175621","20260907_175739"):
    for name in ("rgb-timing-input.u8","rgb-timing-index.json"):
        local=ROOT/".dagr-runs/user-recordings-sept07"/session/name
        temp=f"/data/local/tmp/{session}-{name}"
        subprocess.run([ADB,"-s",__import__("os").environ["ANDROID_SERIAL"],"push",str(local),temp],check=True)
        subprocess.run([ADB,"-s",__import__("os").environ["ANDROID_SERIAL"],"shell","run-as","com.example.handyevent","cp",temp,f"files/recordings/{session}/{name}"],check=True)
        print(session,name,flush=True)
