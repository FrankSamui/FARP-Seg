"""Build a self-contained Windows application directory for Inno Setup."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
def prune_runtime(packages):
    assert packages.resolve().is_relative_to(ROOT.resolve())
    for folder in sorted(packages.rglob('tests'),key=lambda p:len(p.parts),reverse=True):
        if folder.is_dir():shutil.rmtree(folder)
    qt=packages/'PyQt5'
    if (qt/'Qt5/qml').exists():shutil.rmtree(qt/'Qt5/qml')
    for file in qt.glob('*.pyd'):
        if not file.name.startswith(('QtCore.','QtGui.','QtWidgets.','sip.')):file.unlink()
    for file in qt.rglob('*.pyi'):file.unlink()
    keep={'qt5core.dll','qt5gui.dll','qt5widgets.dll','msvcp140.dll','msvcp140_1.dll','vcruntime140.dll','vcruntime140_1.dll','concrt140.dll','d3dcompiler_47.dll','libegl.dll','libglesv2.dll','opengl32sw.dll'}
    for file in (qt/'Qt5/bin').glob('*'):
        if file.is_file() and file.name.lower() not in keep:file.unlink()
    plugins=qt/'Qt5/plugins'
    for folder in plugins.iterdir():
        if folder.is_dir() and folder.name not in ('platforms','styles','imageformats'):shutil.rmtree(folder)
    for file in (plugins/'platforms').glob('*'):
        if file.name not in ('qwindows.dll','qoffscreen.dll','qminimal.dll'):file.unlink()
    (plugins/'imageformats/qsvg.dll').unlink(missing_ok=True)
    translations=qt/'Qt5/translations'
    if translations.exists():
        for file in translations.iterdir():
            if file.is_file() and file.name!='qtbase_zh_CN.qm':file.unlink()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'dist/FARP-Seg')
    p.add_argument('--runtime-zip',type=Path)
    p.add_argument('--site-packages',type=Path)
    args=p.parse_args();dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    runtime=dest/'runtime';runtime.mkdir(exist_ok=True)
    archive=args.runtime_zip or ROOT/'build/python-3.11.9-embed-amd64.zip'
    if not archive.exists():
        archive.parent.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve('https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip',archive)
    with zipfile.ZipFile(archive) as z:z.extractall(runtime)
    (runtime/'python311._pth').write_text('python311.zip\n.\nLib\nLib/site-packages\n../software\nimport site\n',encoding='utf-8')
    packages=runtime/'Lib/site-packages';packages.mkdir(parents=True,exist_ok=True)
    if args.site_packages:
        excluded=('pip','setuptools','pkg_resources','PyInstaller','_pyinstaller_hooks_contrib','altgraph','pefile','peutils','win32ctypes','pywin32_ctypes')
        for item in args.site_packages.iterdir():
            if any(item.name==x or item.name.startswith(x+'-') for x in excluded):continue
            if item.name=='__pycache__':continue
            if item.is_dir():shutil.copytree(item,packages/item.name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo'))
            else:shutil.copyfile(item,packages/item.name)
    else:
        subprocess.run([sys.executable,'-m','pip','install','--only-binary=:all:','--target',str(packages),'-r',str(ROOT/'packaging/requirements-windows.txt')],check=True)
    prune_runtime(packages)
    source=ROOT/'software';target=dest/'software';target.mkdir(exist_ok=True)
    for file in source.glob('*.py'):shutil.copyfile(file,target/file.name)
    shutil.copytree(source/'kernels',target/'kernels',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(source/'resources',target/'resources',dirs_exist_ok=True)
    compiler=Path(__import__('os').environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    subprocess.run([str(compiler),'/nologo','/target:winexe','/platform:x64','/out:'+str(dest/'FARP-Seg.exe'),str(ROOT/'packaging/launcher.cs')],check=True)
    for name in ('README.md','LICENSE'):shutil.copyfile(ROOT/name,dest/name)
    print(dest)
if __name__=='__main__':main()
