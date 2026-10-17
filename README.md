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

## 默认 .hdf 打开方式（Windows）

打开 `File > .hdf Default Application...`，可以查看当前默认程序，并备份、切换或恢复 `.hdf` 的打开方式。

- `Back Up Current`：记录当前默认程序的名称、ProgID、可执行文件和打开命令。备份保存在 `%LOCALAPPDATA%\hdfviewer\hdf-association.json`；覆盖已有备份前会确认。
- `Set hdfviewer as Default...`：首次操作自动备份原程序，之后重复操作保留该备份；将 hdfviewer 注册为当前用户的候选应用，并打开 Windows 默认应用设置。选择 `.hdf`，将其设为 hdfviewer；若系统只打开设置首页，请在默认应用中搜索 `.hdf`。
- `Restore Saved Default...`：显示备份中的原程序并打开 Windows 设置，手动将 `.hdf` 切回该程序。返回窗口点击 `Refresh`，程序会重新查询实际关联；只有与目标一致时才显示验证成功。取消系统设置不会被视为成功。

Windows 10/11 要求默认应用切换在系统界面确认，因此此功能不提供静默强制覆盖，也不回写 `UserChoice` 或备份的保护哈希。备份用于识别和核验原程序；若原程序已卸载，需要先重装。原先未设置默认程序的状态可以记录，但无法通过此功能自动恢复为“未关联”。

源码运行时会使用 Windows 自带的 .NET Framework 编译器生成小型启动器 `build\association\hdfviewer.exe`，并将其注册为候选应用。启动器调用当前 Python 环境的 `pythonw.exe` 和本项目的 `main.py`，不打包 Python 或数据依赖；若编译器不可用，会提示使用打包版。打包版直接注册自身的 `hdfviewer.exe`。

在候选列表中选择 **hdfviewer**，不要选择 **Python**；直接选择 `pythonw.exe` 会丢失 `main.py` 参数，导致双击 HDF 文件无法启动查看器。若需要浏览 EXE，源码版选择上述 `build\association\hdfviewer.exe`。移动源码目录、虚拟环境或打包后的 EXE 后，需要从新位置重新执行设置操作。注册只针对 `.hdf`（包括 `.HDF`），不改动 `.h5` / `.hdf5`；无需管理员权限。

## 删除

- 表格行头 / 列头菜单支持插入行列，Dataset 的形状随之更新。多维 Dataset 会在所有切片上插入相同行列，新位置先填空值（数值为零），当前页可以继续编辑。结构修改会清空表格撤销记录。

- 在表格行头 / 列头右键选择 `Delete rows` / `Delete columns` 可删除选中行列，Dataset 的形状会随之更新。多维 Dataset 会在所有切片上删除相同行列；结构修改会清空当前表格的撤销记录。一维 Dataset 支持行操作；标量请使用结构树中的 Dataset 删除功能。
- 在左侧结构树中右键 Group / Dataset，选择 `Delete...`，或选中后按 `Delete`。程序会弹出确认框，显示完整路径；删除 Group 会同时删除其全部内容，默认选择为“否”。
- 列删除和对象删除都先记为未保存修改，点击 `Save` 才写入原文件，`Save As...` 则写入副本。关闭时选择不保存即可放弃这些修改。搜索或统计运行期间暂停删除操作。
- 含对象引用、区域引用或维度标尺引用的文件暂不支持表格结构修改（插入或删除行列），程序会在修改前拒绝操作；普通单元格编辑仍可使用。该检查只读类型与属性元数据，不扫描引用值。虚拟、外部存储及多硬链接 Dataset 同样不支持表格结构修改。

## 修复 / 重建 HDF

在 `File > Repair / Rebuild HDF...` 中选择源文件，点击 `Scan` 检查结构。进入该功能时会关闭当前编辑文件；未保存修改沿用保存 / 放弃 / 取消提示。

扫描结果会列出不可读取或暂不支持的对象，并将对应路径填入排除列表。可以修改为其上级 Group，例如把 `/Iteration/GroupIteration` 改为 `/Iteration`，以排除整个迭代结果。点击 `Rebuild to New File...` 后需要再次确认排除路径；程序只写入新的输出文件，不覆盖源文件或已有文件。

重建会复制保留对象，保留属性、数据类型、形状、压缩设置及硬链接关系，并重新打开结果逐块比较所有保留 Dataset 的内容。源文件会进行前后 SHA-256 检查。全部验证通过后才生成结果，同时写入 `<输出文件名>.repair.json` 报告，记录排除路径、扫描问题、每个 Dataset 的内容摘要和文件校验值。失败或取消不会留下可误认为成功的输出文件。

该功能可以绕过损坏分支，保留可读数据；它不会恢复被排除对象中已经丢失的数据。扫描只检查元数据，数据读取错误会在重建或验证时报告，不会自动跳过。当前不支持复制对象 / 区域引用、虚拟 Dataset 或外部存储 Dataset；需要明确排除这些对象。软链接和外部链接按定义保留，其目标不属于数据验证范围。若源文件本身无法打开，或根 Group 的结构无法读取，则无法使用此方式重建。

任务在后台执行，窗口显示进度并提供取消；复制单个大 Dataset 时，取消需等待该对象复制完成。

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

自动测试默认隐藏所有 Tk 主窗口和子窗口，搜索 / 统计窗口的重新显示也会被测试夹具拦截；仍使用真实 Tk、tksheet、事件循环和 HDF5 文件验证行为。需要可用的 Tcl/Tk 图形环境，但运行时不会显示测试窗口。这些检查不包含窗口实际显示后的布局、焦点或视觉验收。
