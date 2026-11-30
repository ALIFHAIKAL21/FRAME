"""
Download portable Microsoft OpenJDK 17 and extract to .tools/jdk
"""
import urllib.request
import zipfile
import pathlib
import sys
import time

tools_dir = pathlib.Path("c:/Ngoding/xau_deep_sniper/.tools")
tools_dir.mkdir(parents=True, exist_ok=True)
jdk_dir = tools_dir / "jdk17"
zip_path = tools_dir / "openjdk17.zip"

url = "https://download.visualstudio.microsoft.com/download/pr/58dca6c6-c3c9-4daa-8e17-b7d0df501afc/667a0e2c93e1aab8df0707a31c42d190/microsoft-jdk-17.0.12-windows-x64.zip"

def download_and_extract():
    if (jdk_dir / "bin" / "java.exe").exists():
        print("JDK already exists at", jdk_dir)
        return

    print("Downloading Microsoft OpenJDK 17 (186 MB)...")
    t0 = time.time()
    
    def reporthook(blocknum, blocksize, totalsize):
        if blocknum % 1000 == 0:
            read = blocknum * blocksize
            pct = min(100.0, (read / totalsize) * 100) if totalsize > 0 else 0
            mb = read / (1024 * 1024)
            print(f"Downloaded {mb:.1f} MB ({pct:.1f}%)...")

    urllib.request.urlretrieve(url, zip_path, reporthook)
    print(f"Download complete in {time.time() - t0:.1f}s. Extracting...")

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # Extract files, flattening the top folder if needed
        for member in zip_ref.namelist():
            # Skip top-level dir name (e.g. jdk-17.0.12+7/)
            parts = member.split('/', 1)
            if len(parts) > 1 and parts[1]:
                target = jdk_dir / parts[1]
                if member.endswith('/'):
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zip_ref.open(member) as src, open(target, 'wb') as dst:
                        dst.write(src.read())

    print("Extraction complete! Cleaning up zip...")
    zip_path.unlink(missing_ok=True)
    print("JDK ready at:", jdk_dir / "bin" / "java.exe")

if __name__ == "__main__":
    download_and_extract()

