"""
Setup lightweight Android build tools (android.jar, aapt2.exe, r8.jar)
for standalone local APK compilation without full Android Studio.
"""
import urllib.request
import zipfile
import pathlib
import sys
import time

android_tools = pathlib.Path("c:/Ngoding/xau_deep_sniper/.tools/android")
android_tools.mkdir(parents=True, exist_ok=True)

TOOLS = {
    "aapt2_jar": {
        "url": "https://dl.google.com/android/maven2/com/android/tools/build/aapt2/8.2.0-10154469/aapt2-8.2.0-10154469-windows.jar",
        "file": android_tools / "aapt2_windows.jar"
    },
    "r8_jar": {
        "url": "https://dl.google.com/android/maven2/com/android/tools/r8/8.2.42/r8-8.2.42.jar",
        "file": android_tools / "r8.jar"
    },
    "android_jar": {
        "url": "https://raw.githubusercontent.com/Sable/android-platforms/master/android-33/android.jar",
        "file": android_tools / "android.jar"
    }
}

def setup():
    for name, item in TOOLS.items():
        dst = item["file"]
        if dst.exists() and dst.stat().st_size > 1000:
            print(f"{name} already exists ({dst.stat().st_size / (1024*1024):.1f} MB)")
            continue
        print(f"Downloading {name}...")
        t0 = time.time()
        req = urllib.request.Request(item["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(dst, "wb") as f:
            while chunk := resp.read(65536):
                f.write(chunk)
        print(f"Downloaded {name} ({dst.stat().st_size / (1024*1024):.1f} MB) in {time.time() - t0:.1f}s")

    # Extract aapt2.exe from aapt2_windows.jar
    aapt2_exe = android_tools / "aapt2.exe"
    if not aapt2_exe.exists():
        print("Extracting aapt2.exe from jar...")
        with zipfile.ZipFile(android_tools / "aapt2_windows.jar", "r") as z:
            for member in z.namelist():
                if member.endswith("aapt2.exe"):
                    with z.open(member) as src, open(aapt2_exe, "wb") as dst:
                        dst.write(src.read())
                    print("Extracted aapt2.exe successfully!")
                    break

    print("Android tools ready at:", android_tools)

if __name__ == "__main__":
    setup()

