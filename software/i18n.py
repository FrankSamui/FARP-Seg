"""Widget translation for the desktop application."""
from PyQt5 import QtCore, QtWidgets as W
from localization import tr, set_language

class ChineseDialogs(QtCore.QTranslator):
    """Fallback for Windows PyQt distributions without qtbase_zh_CN.qm."""
    labels={
        'Look in:':'查找范围：','&Look in:':'查找范围：','File name:':'文件名：',
        'File &name:':'文件名：','&File name:':'文件名：','Files of type:':'文件类型：',
        'File type:':'文件类型：','Save in:':'保存位置：','Directory:':'目录：',
        'Open':'打开','&Open':'打开','Save':'保存','&Save':'保存',
        'Cancel':'取消','&Cancel':'取消','Close':'关闭','&Close':'关闭','OK':'确定',
        '&Yes':'是','&No':'否','Yes':'是','No':'否','Apply':'应用','Reset':'重置',
        'Help':'帮助','Show Details...':'显示详情…','Hide Details...':'隐藏详情…',
        'Name':'名称','Size':'大小','Type':'类型','Date Modified':'修改日期',
        'Date modified':'修改日期','Folder':'文件夹','File Folder':'文件夹',
        'Computer':'计算机','My Computer':'计算机','New Folder':'新建文件夹',
        'Back':'后退','Forward':'前进','Parent Directory':'上级目录',
        'Create New Folder':'新建文件夹','List View':'列表视图','Detail View':'详细视图',
        'Show hidden files':'显示隐藏文件','Show Hidden Files':'显示隐藏文件',
        'Rename':'重命名','&Rename':'重命名','Delete':'删除','&Delete':'删除',
        'All Files (*)':'所有文件 (*)','Select':'选择','Choose':'选择',
        '&Undo':'撤销','&Redo':'重做','Cu&t':'剪切','&Copy':'复制','&Paste':'粘贴',
        'Select All':'全选','Select &All':'全选','Step up':'增加','Step down':'减少',
    }

    def isEmpty(self):return False

    def translate(self,context,sourceText,disambiguation=None,n=-1):
        return self.labels.get(sourceText,sourceText)

def translate_widgets(root):
    """Update text only, preserving widget identities, values and signal connections."""
    for widget in [root]+root.findChildren(W.QWidget):
        widget.setToolTip(tr(widget.toolTip()))
        if isinstance(widget,(W.QLabel,W.QAbstractButton)):widget.setText(tr(widget.text()))
        if isinstance(widget,W.QGroupBox):widget.setTitle(tr(widget.title()))
        if isinstance(widget,W.QLineEdit):widget.setPlaceholderText(tr(widget.placeholderText()))
        if isinstance(widget,W.QComboBox):
            blocked=widget.blockSignals(True)
            for index in range(widget.count()):widget.setItemText(index,tr(widget.itemText(index)))
            widget.blockSignals(blocked)
        if isinstance(widget,W.QTreeWidget):
            for column in range(widget.columnCount()):
                widget.headerItem().setText(column,tr(widget.headerItem().text(column)))
        if isinstance(widget,(W.QDialog,W.QMainWindow)):widget.setWindowTitle(tr(widget.windowTitle()))
        if isinstance(widget,W.QStatusBar):widget.showMessage(tr(widget.currentMessage()))
    for action in root.findChildren(W.QAction):
        action.setText(tr(action.text()));action.setToolTip(tr(action.toolTip()))
