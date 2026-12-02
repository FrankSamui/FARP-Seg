from pathlib import Path
root=Path(SPECPATH).parent
source=root/'software'
a=Analysis([str(source/'cli.py')],pathex=[str(source)],
    datas=[(str(source/'resources'),'resources'),(str(source/'r3_fast.py'),'.'),(str(source/'membrane_r3.py'),'.')],
    hiddenimports=['imagecodecs'],
    excludes=['PyQt5','PyQt6','PySide6','tkinter','torch','tensorflow','matplotlib','pandas','IPython','notebook','pytest'],noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name='farp-seg',console=True)
coll=COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name='FARP-Seg-linux-x86_64')
