"""Create an isolated frozen-runtime mirror plus the explicit scheduling overlay."""
from pathlib import Path
import hashlib,json,shutil

root=Path(__file__).resolve().parents[2]
base=Path('D:/BuildTemp/dagr-runtime-0908')
target=Path('D:/BuildTemp/dagr-pool-ahead-0909')
assert not target.exists()
target.mkdir()
for name in ('build.gradle.kts','settings.gradle.kts','gradle.properties','local.properties'):
    shutil.copy2(base/name,target/name)
shutil.copytree(base/'gradle',target/'gradle')
(target/'app').mkdir()
for p in (base/'app').iterdir():
    if p.is_file():shutil.copy2(p,target/'app'/p.name)
shutil.copytree(base/'app/src',target/'app/src')
print(str(target))
