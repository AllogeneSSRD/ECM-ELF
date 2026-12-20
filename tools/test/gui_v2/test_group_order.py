"""Native Group Order Factor UI: form, import, async GP/native and TOML save.

Uses the audit pointer transport, real DX11 frames and isolated workflow files.
"""
import argparse,ctypes as c,hashlib,json,re,subprocess,time,tomllib,os,shutil
from pathlib import Path
from portable_runtime import copy_tls_runtime
from win32_probe import window,close,capture,user
from renderer_probe import renderer_clean

def clipboard_text():
    user.OpenClipboard.argtypes=[c.c_void_p];user.OpenClipboard.restype=c.c_int
    user.GetClipboardData.argtypes=[c.c_uint];user.GetClipboardData.restype=c.c_void_p
    kernel=c.WinDLL('kernel32',use_last_error=True)
    kernel.GlobalLock.argtypes=[c.c_void_p];kernel.GlobalLock.restype=c.c_void_p
    kernel.GlobalUnlock.argtypes=[c.c_void_p]
    deadline=time.monotonic()+2
    while not user.OpenClipboard(None):
        assert time.monotonic()<deadline,'Clipboard remained busy'
        time.sleep(.025)
    try:
        handle=user.GetClipboardData(13);assert handle
        address=kernel.GlobalLock(handle);assert address
        try:return c.wstring_at(address)
        finally:kernel.GlobalUnlock(handle)
    finally:user.CloseClipboard()


def main():
    p=argparse.ArgumentParser()
    for key in ['exe','gp','out']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--gp-only',action='store_true',help='Relocate only GUI/XML, with no helper or GMP DLL')
    a=p.parse_args();exe=a.exe.resolve();gp=a.gp.resolve();out=a.out.resolve();out.mkdir();cases=[]
    if a.gp_only:
        portable=out/'bin';portable.mkdir();shutil.copy2(exe,portable/exe.name);shutil.copytree(exe.parent/'localization/v2',portable/'localization/v2');exe=portable/exe.name
        copy_tls_runtime(a.exe.resolve().parent, portable)
        assert not (portable/'ecm_group_order_ui.exe').exists() and not (portable/'gmp-10.dll').exists()
    user.SetThreadDpiAwarenessContext.argtypes=[c.c_void_p];user.SetThreadDpiAwarenessContext.restype=c.c_void_p;user.SetThreadDpiAwarenessContext(c.c_void_p(-4))
    for language,font in [('en',15),('zh',15),('zh',24)]:
        folder=out/f'{language}{font}';folder.mkdir();cfg=folder/'ecm.toml';log=folder/'ui.log'
        cfg.write_text('# retain this comment\nconfig_version=4\n[shared]\nworktodo_file="worktodo.txt"\nworker_count=1\n[gui]\n'
                       f'page=7\nlogs=false\ninspector=false\nscale=1\nbody_font_size={font}\ndisplay_language="{language}"\n'
                       '[worker.1]\nautostart=false\n',encoding='utf-8')
        files=[folder/'results.json.txt',folder/'results.json_2.txt']
        for index,path in enumerate(files):
            row=dict(status='F',worktype='ECM',factors=['1009'],exponent=5237)
            if index:row['Edwards']=dict(sigma=26)
            else:row.update(sigma=26,param=1)
            path.write_text(json.dumps(row)+'\n',encoding='utf-8')
        originals=[path.read_bytes() for path in files]
        si=subprocess.STARTUPINFO();si.dwFlags=subprocess.STARTF_USESHOWWINDOW;si.wShowWindow=0
        env=os.environ.copy();env['PATH']=str(gp.parent)+os.pathsep+env.get('PATH','')
        proc=subprocess.Popen([str(exe),'--config',str(cfg),'--diagnostics',str(log),'--audit-app','--no-nvml','--no-pet'],cwd=folder,startupinfo=si,env=env)
        hwnd=window(proc.pid,'ecm_gui_v2');user.SetWindowPos(hwnd,None,20,20,1920,1400,0x14);user.ShowWindow(hwnd,4)
        def samples():
            content=log.read_text(encoding='utf-8');cut=content.rfind('\ninteraction_sample:');content=content[:cut] if cut>=0 else ''
            rows=[dict(re.findall(r'(\w+)=([^\s]+)',line)) for line in content.splitlines() if line.startswith('group_order_ui:')]
            return rows[-1] if rows else {}
        def wait(predicate):
            end=time.monotonic()+40
            while time.monotonic()<end:
                row=samples()
                if row and predicate(row):return row
                assert proc.poll() is None;time.sleep(.05)
            raise AssertionError(samples())
        def pointer(pos,action):
            x,y=map(round,pos);before=log.read_text(encoding='utf-8').count('\ninteraction_sample:')
            user.PostMessageW(hwnd,0x8021,action,(y<<16)|(x&65535));end=time.monotonic()+8
            while log.read_text(encoding='utf-8').count('\ninteraction_sample:')<before+2:
                assert proc.poll() is None and time.monotonic()<end;time.sleep(.025)
        def click(key):
            time.sleep(.15) # Result/stale hints can change the following controls' Y positions.
            pos=tuple(map(float,samples()[key].split(',')))
            for action in [0,1,2]:pointer(pos,action)
            time.sleep(.15)
        def type_text(value):
            for ch in value:
                if ch=='\b':
                    user.PostMessageW(hwnd,0x100,8,0);time.sleep(.06);user.PostMessageW(hwnd,0x101,8,0);time.sleep(.06)
                else:user.PostMessageW(hwnd,0x102,ord(ch),0)
            time.sleep(.2)
        def backend(index):
            click('go_algorithm');wait(lambda r:f'go_backend{index}' in r);time.sleep(.3);click(f'go_backend{index}');wait(lambda r:r['backend']==str(index))
        def row_geometry():
            row=samples();coords=[tuple(map(float,row[key].split(','))) for key in ['go_gp','go_browse','save','go_algorithm']]
            assert all(coords[n][0]<coords[n+1][0] for n in range(3)),coords
            assert max(v[1] for v in coords)-min(v[1] for v in coords)<=1,coords
        try:
            wait(lambda r:r['files']=='2' and 'factor' in r and 'curve1' in r)
            initial=samples();
            if a.gp_only:backend(1)
            assert initial.get('input_sigma','')=='' and initial['sigma_min']=='6'
            click('factor');type_text('1009');click('calculate')
            empty=wait(lambda r:int(r['completions'])==1);assert empty['busy']=='0' and empty['toast_error']=='1'
            capture(hwnd,folder/'empty-sigma.png')
            click('curve1');wait(lambda r:r['profile']=='1' and r['sigma_min']=='1');assert samples().get('input_sigma','')==''
            click('curve0');wait(lambda r:r['profile']=='0' and r['sigma_min']=='6')
            click('sigma');type_text('26')
            wait(lambda r:r.get('input_factor')=='1009' and r.get('input_sigma')=='26')
            row_geometry();click('save');time.sleep(.2)
            saved=tomllib.loads(cfg.read_text(encoding='utf-8'));assert saved['gui']['group_order_gp']==str(gp) and saved['shared']['worker_count']==1 and saved['worker']['1']['autostart'] is False
            assert cfg.read_text(encoding='utf-8').startswith('# retain this comment')
            if not a.gp_only:backend(2)
            click('calculate');r=wait(lambda r:r.get('status')=='complete' and r['busy']=='0');assert int(r['group'])%int(r['point'])==0
            assert r['success']=='1' and r['toast_error']=='0' and int(r['toast_count'])>0
            lo=tuple(map(float,r['output_min'].split(',')));hi=tuple(map(float,r['output_max'].split(',')))
            start=(lo[0]+1,lo[1]+font*.5+2);end=(hi[0]-4,hi[1]-3)
            pointer(start,0);pointer(start,1);pointer(end,0);pointer(end,2)
            selected=wait(lambda r:int(r['text_selection'])>0)
            type_text('x');assert samples()['group']==r['group'] and samples()['point']==r['point']
            capture(hwnd,folder/'selected-output.png')
            click('go_copy');copied=clipboard_text()
            assert '#E(F_p): ' in copied and 'ord(P): ' in copied and '\n    = ' in copied and '×' in copied
            assert not any(text in copied for text in ['primality','proven','素数','已证明','"protocol"'])
            (folder/'copied.txt').write_text(copied,encoding='utf-8')
            completed=int(r['completions']);click('calculate');r=wait(lambda r:int(r['completions'])==completed+1 and r['busy']=='0')
            assert r['success']=='1' and r['toast_error']=='0'
            # Composite input preserves separate selectable/copyable prime-field results.
            click('factor');type_text('\b'*4+'1022117');click('calculate');r=wait(lambda r:int(r['completions'])==completed+2 and r['busy']=='0')
            assert r['status']=='complete' and r['success']=='1' and r['toast_error']=='0'
            click('go_copy');composite=clipboard_text()
            assert 'n = 1022117' in composite and 'p = 1009' in composite and 'p = 1013' in composite
            assert composite.count('#E(F_p): ')==2 and composite.count('ord(P): ')==2
            (folder/'composite-copied.txt').write_text(composite,encoding='utf-8');capture(hwnd,folder/'composite-result.png')
            # Unsupported small characteristic stays local to that component.
            click('factor');type_text('\b'*7+'2018');click('calculate');r=wait(lambda r:int(r['completions'])==completed+3 and r['busy']=='0')
            assert r['status']=='partial' and r['success']=='0' and r['toast_error']=='1'
            click('go_copy');partial=clipboard_text();assert 'p = 2' in partial and 'p = 1009' in partial and '#E(F_p): 996' in partial
            # Malformed input still fails before spawning.
            click('factor');type_text('\b'*4+'1009');click('sigma');type_text('\b'*2+'x');click('calculate')
            r=wait(lambda r:int(r['completions'])==completed+4);assert r['success']=='0' and r['toast_error']=='1'
            click('sigma');type_text('\b'+'26');click('calculate');r=wait(lambda r:int(r['completions'])==completed+5 and r['busy']=='0')
            assert r['success']=='1' and r['status']=='complete'
            capture(hwnd,folder/('auto-gp-result.png' if a.gp_only else 'native-result.png'))
            click('curve2');time.sleep(.1);assert samples()['profile']=='0','Unsupported Edwards choice must stay disabled'
            if not a.gp_only:
                # User's larger prime now completes in the native library,
                # including the primality proof, without a GP process.
                completed=int(samples()['completions']);click('factor');type_text('\b'*4+'3436193553215096358758503')
                click('sigma');type_text('\b'*2+'1955774944');click('calculate')
                r=wait(lambda r:int(r['completions'])==completed+1 and r['busy']=='0')
                assert r['backend']=='2' and r['status']=='complete' and r['group']=='3436193553215760556775100' and r['point']=='286349462767980046397925'
                assert r['native_engine']=='pari' and r['all_proven']=='1'
                assert r['success']=='1' and r['toast_error']=='0'
                capture(hwnd,folder/'large-native-result.png')
                backend(3);click('calculate')
                r=wait(lambda r:int(r['completions'])==completed+2 and r['busy']=='0')
                assert r['backend']=='3' and r['native_engine']=='elkies' and r['status']=='complete',r
                assert r['group']=='3436193553215760556775100' and r['point']=='286349462767980046397925'
                assert r['all_proven']=='0' and r['success']=='1' and r['toast_error']=='0'
                capture(hwnd,folder/'elkies-result.png')
            # The two real result-file shapes restore parameterization, sigma and p.
            imported=[]
            for index in range(2):
                click('go_files');wait(lambda r:f'go_file{index}' in r);time.sleep(.3);click(f'go_file{index}')
                wait(lambda r:r['selected']==str(index) and r['records']=='1' and 'go_record0' in r)
                click('go_record0');r=wait(lambda r:r['profile'] in ['1','3']);imported.append(int(r['profile']))
            assert sorted(imported)==[1,3],imported
            selected=samples()['selected'];click('go_refresh');wait(lambda r:r['selected']==selected and r['records']=='1')
            backend(1);click('calculate');r=wait(lambda r:r['busy']=='0' and r.get('status')=='complete' and r.get('group')=='1024' and r.get('point')=='32');assert r['profile']=='1'
            capture(hwnd,folder/'gp-import-result.png')
            user.SetWindowPos(hwnd,None,20,20,900,1200,0x14);time.sleep(.5);r=samples()
            row_geometry()
            for key in ['factor','sigma','calculate','save','go_gp']:
                x,y=map(float,r[key].split(','));assert 20<x<920 and 20<y<1220,(key,r)
            capture(hwnd,folder/'narrow.png');cases.append(dict(language=language,font=font,imported_profiles=imported,narrow_width=900,retest_toast=True,async_failure_toast=True,validation_failure_toast=True,plain_math_copy=True,empty_sigma_hint=True,mouse_text_selection=True))
        except BaseException:
            capture(hwnd,folder/'failure.png');raise
        finally:close(proc,hwnd)
        assert [path.read_bytes() for path in files]==originals
        assert renderer_clean(log.read_text(encoding='utf-8'),'dx11')
    result=dict(passed=True,cases=cases,exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),no_worker_or_gpu=True,gp_without_helper_or_gmp=a.gp_only)
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
