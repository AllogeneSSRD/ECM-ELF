"""Exercise page dragging, live language controls, snapshot charts and preferences on restart."""
import argparse,ctypes as c,hashlib,json,os,re,subprocess,time,tomllib
from pathlib import Path
from renderer_probe import renderer_args,renderer_clean
from language_probe import select_language
from win32_probe import window,close,user,capture

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--renderer',choices=['dx11','vulkan'],default='dx11')
    for name in ['exe','out','layers']:parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve();out.mkdir();exe=args.exe.resolve()
    cfg=out/'ecm.toml';cfg.write_text('config_version=4\n[shared]\nworker_count=1\nworktodo_file="worktodo.txt"\n[stage1]\ntarget="cpu"\n[stage2]\nb2_ratio=0\n[worker.1]\nname="Worker #1"\nautostart=false\n',encoding='utf-8')
    before=tomllib.loads(cfg.read_text(encoding='utf-8'))
    env=os.environ.copy();env['VK_LAYER_PATH']=str(args.layers.resolve())
    user.SetThreadDpiAwarenessContext.argtypes=[c.c_void_p];user.SetThreadDpiAwarenessContext.restype=c.c_void_p
    assert user.SetThreadDpiAwarenessContext(c.c_void_p(-4))
    logs=[]
    def launch(name,extra=()):
        log=out/(name+'.log');logs.append(log)
        startup=subprocess.STARTUPINFO();startup.dwFlags=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
        proc=subprocess.Popen([str(exe),'--config',str(cfg),'--diagnostics',str(log),'--audit-app',*renderer_args(args.renderer),'--no-nvml',*extra],cwd=out,env=env,startupinfo=startup)
        hwnd=window(proc.pid,'ecm_gui_v2');user.SetWindowPos(hwnd,None,60,80,1920,1200,0x14);user.ShowWindow(hwnd,4)
        return proc,hwnd,log
    def snapshots(log):
        return [dict(re.findall(r'(\w+)=([-\d.,]+)',line)) for line in log.read_text(encoding='utf-8').splitlines() if line.startswith('usability_sample:')]
    def wait(proc,log,predicate):
        end=time.monotonic()+12
        while time.monotonic()<end:
            values=snapshots(log)
            if values and predicate(values[-1]):return values[-1]
            assert proc.poll() is None;time.sleep(.05)
        raise AssertionError(log.read_text(encoding='utf-8')[-3000:])
    def point(value):
        x,y=map(int,value.split(','));assert x>=0 and y>=0,value;return (y<<16)|(x&65535)
    def click(hwnd,value):
        packed=point(value);user.PostMessageW(hwnd,0x8021,0,packed);time.sleep(.2)
        user.PostMessageW(hwnd,0x8021,1,packed);time.sleep(.2);user.PostMessageW(hwnd,0x8021,2,packed);time.sleep(.3)
    def drag(hwnd,source,target):
        start=point(source);end=point(target);user.PostMessageW(hwnd,0x8021,0,start);time.sleep(.2)
        user.PostMessageW(hwnd,0x8021,1,start);time.sleep(.45)
        sx,sy=map(int,source.split(','));tx,ty=map(int,target.split(','))
        for i in range(1,9):
            x=round(sx+(tx-sx)*i/8);y=round(sy+(ty-sy)*i/8);user.PostMessageW(hwnd,0x8021,0,(y<<16)|(x&65535));time.sleep(.1)
        time.sleep(.2);user.PostMessageW(hwnd,0x8021,2,end);time.sleep(.4)
    proc,hwnd,log=launch('first')
    try:
        s=wait(proc,log,lambda v:v['page']=='0' and int(v['nav4'].split(',')[0])>0)
        drag(hwnd,s['nav4'],s['drop']);s=wait(proc,log,lambda v:v['mask']=='16')
        drag(hwnd,s['nav3'],s['drop']);s=wait(proc,log,lambda v:v['mask']=='24' and int(v['calculate'].split(',')[0])>0)
        click(hwnd,s['calculate']);s=wait(proc,log,lambda v:v['charts']=='1');capture(hwnd,out/'right-probability-charts.png')
        click(hwnd,s['nav5']);wait(proc,log,lambda v:v['settings']=='1')
        select_language(hwnd,log,'chineseSimplified.xml');s=wait(proc,log,lambda v:v['zh']=='1');capture(hwnd,out/'settings-zh.png')
        select_language(hwnd,log,'english.xml');s=wait(proc,log,lambda v:v['zh']=='0')
        select_language(hwnd,log,'chineseSimplified.xml');s=wait(proc,log,lambda v:v['zh']=='1')
        s=wait(proc,log,lambda v:v['settings']=='1' and int(v['save'].split(',')[1])>0)
        click(hwnd,s['save'])
        end=time.monotonic()+5
        while time.monotonic()<end:
            saved=tomllib.loads(cfg.read_text(encoding='utf-8')).get('gui',{})
            if saved.get('right_pages')==24 and saved.get('display_language')=='zh':break
            time.sleep(.05)
        else:raise AssertionError('preferences were not saved into ecm.toml')
        # Computation is a dedicated category in the independent settings shell.
        categories=[dict(re.findall(r'(\w+)=([-\d.,]+)',line)) for line in log.read_text(encoding='utf-8').splitlines() if line.startswith('settings_sample:')][-1]
        click(hwnd,categories['category5']);s=wait(proc,log,lambda v:v['settings_category']=='5' and int(v['search'].split(',')[0])>0)
        click(hwnd,s['search'])
        for letter in 'target':user.PostMessageW(hwnd,0x102,ord(letter),0)
        s=wait(proc,log,lambda v:v['matches']=='1');capture(hwnd,out/'settings-search.png')
        for letter in '_no_such_field':user.PostMessageW(hwnd,0x102,ord(letter),0)
        s=wait(proc,log,lambda v:v['matches']=='0')
        dialog=[dict(re.findall(r'(\w+)=([-\d.,]+)',line)) for line in log.read_text(encoding='utf-8').splitlines() if line.startswith('settings_sample:')][-1]
        click(hwnd,dialog['close']);wait(proc,log,lambda v:v['settings']=='0')
        click(hwnd,s['tool4']);time.sleep(.3)
        close_tab=[dict(re.findall(r'(\w+)=([-\d.,]+)',line)) for line in log.read_text(encoding='utf-8').splitlines() if line.startswith('navigation_sample:')][-1]
        click(hwnd,close_tab['close4']);s=wait(proc,log,lambda v:v['mask']=='8' and v['page']=='4')
        user.SetWindowPos(hwnd,None,60,80,800,650,0x14);time.sleep(.6);capture(hwnd,out/'narrow-right-tools.png')
    except BaseException:
        capture(hwnd,out/'failure-first.png');raise
    finally:close(proc,hwnd)
    assert proc.returncode==0
    proc,hwnd,log=launch('restart',['--theme','light'])
    try:
        s=wait(proc,log,lambda v:v['mask']=='8' and v['zh']=='1' and int(v['calculate'].split(',')[0])>0)
        click(hwnd,s['calculate']);s=wait(proc,log,lambda v:v['charts']=='1');capture(hwnd,out/'restored-light-charts.png')
        close_tab=[dict(re.findall(r'(\w+)=([-\d.,]+)',line)) for line in log.read_text(encoding='utf-8').splitlines() if line.startswith('navigation_sample:')][-1]
        click(hwnd,close_tab['close3']);s=wait(proc,log,lambda v:v['mask']=='0' and v['page']=='3')
    finally:close(proc,hwnd)
    after=tomllib.loads(cfg.read_text(encoding='utf-8'));after.pop('gui')
    assert proc.returncode==0 and after==before
    proc,hwnd,log=launch('font-rescue',['--simulate-missing-cjk','--language','en'])
    try:
        s=wait(proc,log,lambda v:int(v['nav5'].split(',')[0])>0);click(hwnd,s['nav5'])
        wait(proc,log,lambda v:v['settings']=='1');select_language(hwnd,log,'chineseSimplified.xml');time.sleep(.8)
        s=wait(proc,log,lambda v:v['zh']=='0');count=log.read_text(encoding='utf-8').count('fonts: ');time.sleep(.8)
        assert log.read_text(encoding='utf-8').count('fonts: ')==count and count<=3
        assert 'Chinese font unavailable' in log.read_text(encoding='utf-8');capture(hwnd,out/'font-rescue.png')
    finally:close(proc,hwnd)
    assert proc.returncode==0
    for log in logs:assert renderer_clean(log.read_text(encoding='utf-8'),args.renderer)
    result=dict(renderer=args.renderer,passed=True,exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),long_press_to_right_and_close_to_return=True,
                clicked_live_language_both_directions=True,clicked_snapshot=True,explicit_save_and_restart=True,
                settings_search_and_empty_state=True,live_font_rescue_without_retry_loop=True,
                grouped_settings_window=True,
                actual_snapshot_dark_and_light=True,
                narrow_right_tabs=True,business_unchanged=True,limits=['Pointer events use the explicit test seam; physical IME and different monitor DPI remain unqualified.'])
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
