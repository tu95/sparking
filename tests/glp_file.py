"""Host-only tests. Build and run from the repository root with python3 tests/glp_file.py."""
import hashlib, struct, tempfile, subprocess, pathlib
def gguf(mode='project',hook='hc_fold_pre_engram',version=3,bad_sha=False,bad_offset=False,unit=1.,duplicate=False):
    def u(n):return struct.pack('<I',n)
    def q(n):return struct.pack('<Q',n)
    def s(x):return q(len(x))+x.encode()
    data=(struct.pack('<f',unit)+bytes(5119*4))*30
    digest=hashlib.sha256(data).hexdigest()
    h=b'GGUF'+u(3)+q(30)+q(4)
    h+=s('glp.mode')+u(8)+s(mode)+s('glp.spec_version')+u(4)+u(version)
    h+=s('glp.hook_point')+u(8)+s(hook)+s('glp.content_sha256')+u(8)+s('0'*64 if bad_sha else digest)
    for i in range(30):
        h+=s('direction.'+str(1 if duplicate else i+1))+u(1)+q(5120)+u(0)+q(i*20480+(999999 if bad_offset else 0))
    return h+bytes(-len(h)%32)+data
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp)
    src=root/'check.cpp'
    src.write_text('''#include "model/glp.h"
int main(int argc,char** argv) {
 model::GlpHostData hd;
 std::string err;
 bool ok=model::glp_parse_gguf(argv[1],5120,40,-1,&hd,&err,argc==3);
 if(!ok) return hd.layers.empty() && hd.dirs.empty() ? 1 : 2;
 return hd.layers.size()==30 && hd.dirs.size()==30 && hd.layers.back()==30 ? 0 : 3;
}''')
    exe=root/'check'
    subprocess.run(['c++','-std=c++20','-Iengine',str(src),'-o',str(exe)],check=True)
    f=root/'fixture.gguf'
    for i,b in enumerate([gguf(),gguf()[:-1],gguf(mode='bad'),gguf(version=2),gguf(hook='bad'),gguf(bad_sha=True),gguf(bad_offset=True),gguf(unit=.1),gguf(unit=float('nan')),gguf(duplicate=True),gguf()]):
        f.write_bytes(b)
        r=subprocess.run([str(exe),str(f)]+(['pinned'] if i==10 else []))
        assert r.returncode==int(i!=0),(i,r.returncode)
    print('PASS 11 file checks including production rejection of synthetic GGUF')
