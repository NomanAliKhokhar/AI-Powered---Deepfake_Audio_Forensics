import importlib
import subprocess
import sys

with open("requirements.txt") as f:
    reqs = [line.strip().split("==")[0] for line in f if line.strip() and not line.startswith("#")]

installed = []
failed = []

print("\n🔍 Checking and fixing missing modules...\n")

for r in reqs:
    try:
        __import__("sklearn" if r == "scikit-learn" else r)
        print(f"✅ {r:<20} already installed")
        installed.append(r)
    except ImportError:
        print(f"❌ {r:<20} missing, attempting installation...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", r], check=True)
            __import__("sklearn" if r == "scikit-learn" else r)
            print(f"✅ Installed successfully: {r}")
            installed.append(r)
        except Exception as e:
            print(f"⚠️  Failed to install {r}: {e}")
            failed.append(r)
    except Exception as e:
        print(f"⚠️  Error while importing {r}: {e}")
        failed.append(r)
    print("-" * 60)

print("\n📊 Final Summary")
print("=" * 60)
print(f"✅ Total installed or already working: {len(installed)}")
print(f"❌ Total failed: {len(failed)}")

if failed:
    print("\n⚠️  The following modules encountered issues:")
    for f in failed:
        print(f"   - {f}")

print("\n✔️  Check completed.\n")
