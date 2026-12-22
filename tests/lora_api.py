"""Run with dsfront binary and tokenizer.json. Local-only wire tests, no inference."""
import json, socket, struct, subprocess, sys, tempfile, threading, time, urllib.request, urllib.error
from pathlib import Path
BASE='deepseek-v4.1-flash'
ALT=BASE+'-uncensored'
def run(d,dual):
    seen=[]
    uds=socket.socket(socket.AF_UNIX)
    path=d+'/s'
    uds.bind(path)
    uds.listen()
    def mock():
        c,_=uds.accept()
        def send(t,b): c.sendall(struct.pack('<IHH',len(b),t,0)+b)
        name=(BASE+('+lora1214' if dual else '')).encode()
        send(129,struct.pack('<6I',1,131072,129280,1,16,len(name))+name)
        with c, c.makefile('rb') as f:
            while h:=f.read(8):
                n,t,_=struct.unpack('<IHH',h)
                p=f.read(n)
                if t!=2: continue
                req,sess,parent=struct.unpack_from('<QQQ',p)
                flags,_,_,_,np=struct.unpack_from('<5I',p,48)
                seen.append((sess,parent,flags))
                send(130,struct.pack('<QIII',req,1,0,42))
                send(131,struct.pack('<QIIIIQQQII',req,0,np,0,1,0,1,1,0,0))
    threading.Thread(target=mock,daemon=True).start()
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        addr='127.0.0.1:'+str(s.getsockname()[1])
    proc=subprocess.Popen([sys.argv[1],'serve','--engine-socket',path,'--listen',addr,'--tokenizer',sys.argv[2],'--no-thinking'])
    try:
        def call(endpoint,data=None):
            req=urllib.request.Request('http://'+addr+'/v1/'+endpoint,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
            try:
                with urllib.request.urlopen(req,timeout=8) as r: return r.status,json.load(r)
            except urllib.error.HTTPError as e:return e.code,e.read()[:200]
        for i in range(120):
            assert proc.poll() is None
            try:
                code,out=call('models')
                if code==200 and (not dual or len(out['data'])==1): break
            except OSError:pass
            time.sleep(.05)
        assert [x['id'] for x in out['data']]==([ALT] if dual else []),out
        msg=[dict(role='user',content='Write one letter. '*24)]
        for ep,fields in [('chat/completions',dict(messages=msg,max_tokens=4)),('completions',dict(prompt='Hello '*35,max_tokens=4)),('responses',dict(input='Hello '*35,max_output_tokens=16)),('messages',dict(messages=msg,max_tokens=4))]:
            for model in (BASE,ALT,BASE+'-weightless',ALT):
                before=len(seen)
                code,out=call(ep,dict(model=model,**fields))
                if model!=ALT or not dual:
                    assert 400<=code<500 and len(seen)==before,(ep,code,out)
                    continue
                assert code==200 and out['model']==model and len(seen)==before+1,(ep,code,out,seen)
                sid,parent,flags=seen[-1]
                assert bool(sid&(1<<62))==bool(flags&32)==(model==ALT)
                assert not parent or not ((sid^parent)&(1<<62))
        print('PASS dual=',dual,' submits=',len(seen))
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        uds.close()
for dual in (True,False):
    with tempfile.TemporaryDirectory(dir='/tmp') as d:run(d,dual)
