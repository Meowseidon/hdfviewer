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
