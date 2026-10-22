"""Expose the pool-ahead and validated-handoff profiles as default-off live candidates."""
import argparse
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path,default=Path('E:/BuildTemp/handyevent-interframe-0909-01a07ea2'))
    root=p.parse_args().build
    flag=root/'interframe-live-pool-ahead-applied.txt';assert not flag.exists()
    path=root/'app/src/main/java/com/example/handyevent/DagrLiveProcessor.kt'
    s=path.read_text(encoding='utf-8')
    a='internal class DagrLiveProcessor(context: Context, private val interframe: Boolean = false)'
    assert s.count(a)==1
    s=s.replace(a,'internal class DagrLiveProcessor(context: Context, private val interframe: Boolean = false,\n'
        '    private val poolPrepareAheadMode: Int = 0, private val validatedTransfer: Boolean = false)')
    a='            block1StaticChannelsMode = block1StaticChannelsEnabled, layer2ShaderMode = layer2ShaderMode)'
    assert s.count(a)==1
    s=s.replace(a,'            block1StaticChannelsMode = block1StaticChannelsEnabled, layer2ShaderMode = layer2ShaderMode,\n'
        '            poolPrepareAheadMode=poolPrepareAheadMode,vectorizedBlockValidationMode=validatedTransfer,\n'
        '            validatedPoolHandoffMode=validatedTransfer,residentPoolEventsMode=validatedTransfer,\n'
        '            nativeEventValidationMode=validatedTransfer)')
    shutil.copy2(path,root/'interframe-original/before-live-pool-ahead-DagrLiveProcessor.kt')
    path.write_text(s,encoding='utf-8');flag.write_text('Default-off profile parameters; no affinity or thread-priority changes.\n')
    print('Exposed default-off live preparation and transfer candidates')


if __name__=='__main__':main()
