from pathlib import Path
import zipfile,os,getpass,sys,hashlib,shutil
base=Path(__file__).resolve().parents[1]/'private'
base.mkdir(exist_ok=True)
file=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/ICNALE_EE_3.1.zip'
root=base/'editorial-changes-efl/data/ee'
with zipfile.ZipFile(file) as z:
    key=(os.environ.pop('ICNALE_EE_PASSWORD',None) or getpass.getpass('EE password: ')).encode()
    for i in z.infolist():
        p=(root/i.filename).resolve()
        assert p.is_relative_to(root)
        if not i.is_dir():
            p.parent.mkdir(exist_ok=True,parents=True)
            with z.open(i,pwd=key) as s:
                data=s.read()
            if p.exists():assert p.read_bytes()==data
            else:p.write_bytes(data)
    print('CRC verified',len(z.infolist()),hashlib.sha256(file.read_bytes()).hexdigest())
