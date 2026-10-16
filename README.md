# HDF Viewer

一个用于浏览和编辑 HDF5 数据集的轻量 Windows 桌面工具，支持文件拖放、二维表格编辑和多维数据切片。
提供统一的 Find 窗口，支持名称、1×N 字符串和全量数据搜索；搜索结果可跳转到多维数据位置，并支持 Current Page / Entire Dataset 统计。

## 运行

需要 Python 3.10 或更高版本，并在安装 Python 时启用 Tcl/Tk 支持。

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

也可以双击 `run_main.bat`。如果仓库中存在 `.venv`，启动脚本会优先使用该虚拟环境；HDF 文件可以直接拖到脚本或程序窗口中打开。

程序以读写模式打开源文件。`Save` 会修改原文件；需要保留原始数据时，请使用 `Save As...`。

## 删除

- 在表格列头右键选择 `Delete columns` 可真正删除选中列，Dataset 的形状会随之更新。多维 Dataset 会在所有切片上删除相同列；列删除会清空当前表格的撤销记录。标量和一维 Dataset 请使用结构树中的 Dataset 删除功能。
- 在左侧结构树中右键 Group / Dataset，选择 `Delete...`，或选中后按 `Delete`。程序会弹出确认框，显示完整路径；删除 Group 会同时删除其全部内容，默认选择为“否”。
- 列删除和对象删除都先记为未保存修改，点击 `Save` 才写入原文件，`Save As...` 则写入副本。关闭时选择不保存即可放弃这些修改。搜索或统计运行期间暂停删除操作。

## 打包

```powershell
python -m pip install -r requirements-dev.txt
pyinstaller main.spec
```

生成文件位于 `dist/`，不会纳入 Git。

## 检查

```powershell
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```
