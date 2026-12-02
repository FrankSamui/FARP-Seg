from pathlib import Path
root=Path(SPECPATH).parent
source=root/'software'
a=Analysis([str(source/'desktop_launcher.py')],pathex=[str(source)],
    datas=[(str(source/'resources'),'resources'),(str(source/'r3_fast.py'),'.'),(str(source/'membrane_r3.py'),'.')],
    hiddenimports=['app','engine','preprocessing','check_assets','skimage.filters._sato','imagecodecs'],
    excludes=['torch','tensorflow','matplotlib','pandas','IPython','notebook','pytest','tkinter','PySide6','PyQt6'],noarchive=False)
pyz=PYZ(a.pure)
gui=EXE(pyz,a.scripts,[],exclude_binaries=True,name='FARP-Seg',console=False,icon=None,version=str(root/'packaging/version_info.txt'))
worker=EXE(pyz,a.scripts,[],exclude_binaries=True,name='FARP-Seg-worker',console=True,icon=None)
coll=COLLECT(gui,worker,a.binaries,a.datas,strip=False,upx=False,name='FARP-Seg')
