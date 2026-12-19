import { execFileSync } from 'node:child_process';
import { rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const directory = import.meta.dirname;
const runtime = process.env.ARTIFACT_RUNTIME_ROOT;
if (!runtime) throw new Error('Set ARTIFACT_RUNTIME_ROOT to the installed artifact-tool runtime directory');
const require = createRequire(join(runtime, 'loader.cjs'));
const { Workbook, SpreadsheetFile } = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const result = JSON.parse(execFileSync(process.env.FIG4_PYTHON || 'python', [join(directory, '分析.py')],
  { encoding: 'utf8', env: { ...process.env, PYTHONUTF8: '1' } }));
const workbook = Workbook.create();
const number = '#,##0.00';
const precise = '0.00000';

function table(name, title, note, headers, rows, widths, formats = {}) {
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
  sheet.getRange('A:A').format.columnWidth = 2.83203125;
  const content = sheet.getRangeByIndexes(1, 1, rows.length + 5, headers.length);
  content.format.font = { name: 'Microsoft YaHei', size: 10 };
  sheet.getRange('B2').values = [[title]];
  sheet.getRange('B2').format.font = { size: 14, bold: true };
  sheet.getRange('B3').values = [[name]];
  sheet.getRange('B4').values = [[note]];
  const header = sheet.getRangeByIndexes(5, 1, 1, headers.length);
  header.values = [headers];
  header.format.fill = '#E9EFF4';
  header.format.font.bold = true;
  header.format.wrapText = true;
  header.format.rowHeight = 30;
  sheet.getRangeByIndexes(6, 1, rows.length, headers.length).values = rows;
  widths.forEach((width, col) => {
    sheet.getRangeByIndexes(5, 1 + col, rows.length + 1, 1).format.columnWidth = width;
    if (formats[col]) {
      sheet.getRangeByIndexes(6, 1 + col, rows.length, 1).format.numberFormat = formats[col];
    }
  });
  if (rows.length > 20) sheet.freezePanes.freezeRows(6);
  return sheet;
}

table('连续阈值', '同城绿度与白天 LST 联合尾部',
  '绿秩 < q 且热秩 ≥ 100−q。两组各用固定的正式有效人口作分母。事件城市指至少有一个本类事件住区的市县。',
  ['q', '热秩下界', 'UV人数', 'RQ人数', 'UV比例 %', 'RQ比例 %', 'UV−RQ pp', 'UV/RQ 比例比',
    '事件中UV %', '相对总体UV占比 倍', 'UV住区', 'RQ住区', 'UV事件城市', 'RQ事件城市',
    '任一类事件城市', '两类均有事件城市'],
  result.thresholds, [6, 10, 15, 15, 12, 12, 12, 12, 13, 15, 11, 11, 12, 12, 14, 15],
  { 2: number, 3: number, 4: precise, 5: precise, 6: precise, 7: precise, 8: precise, 9: precise });
table('共同城市权重', '共同市县中的联合事件人口比例',
  '先以同城同类人口计算比例，再对配对市县等权。CI 为 UV−RQ 的 95% 配对城市 Bootstrap 区间。',
  ['事件', '同城同类分母', '城市数', 'UV均值 %', 'RQ均值 %', 'UV−RQ pp', 'CI下限 pp', 'CI上限 pp', '来源'],
  result.common, [19, 19, 10, 12, 12, 12, 12, 12, 29], { 3: precise, 4: precise, 5: precise, 6: precise, 7: precise });
table('正式阈值复现', '正式 Fig. 4 的两个阈值检查',
  '逐城逐类核对正式住区数和人数，再核对 Fig. 4a 全国人数、分母和比例。',
  ['q', '类别', '有效住区', '事件住区', '有效人口', '事件人口', '复现比例 %', '正式比例 %'],
  result.checks, [8, 10, 13, 13, 18, 18, 16, 16], { 4: number, 5: number, 6: precise, 7: precise });
const diag = table('样本与来源', '固定样本和归档证据',
  `全部有效样本覆盖 ${result.cities} 个统计市县。UV 占全部有效联合人口 ${result.baseline_uv.toFixed(8)}%。`,
  ['类别', '有效住区', '有效人口', '有本类有效样本的市县'], result.diagnostics,
  [27, 18, 20, 24], { 2: number });
diag.getRange('B11:C22').values = [
  ['项目','路径（相对 UV_CODEX）或口径'],
  ['固定逐住区秩','Outputs/2020白天LST_全夏季正式分析/Fig. 4绘图数据.xlsx｜住区绿热相对百分位｜metric_valid / day'],
  ['正式人口核对','Outputs/2020白天LST_全夏季正式分析/2020新版正式分析总表.csv｜pop_sum、city_uid、unit_uid、type'],
  ['正式全国核对','Outputs/Fig4_联合劣势严重程度_正式版/data/a_events.csv'],
  ['正式逐城核对','Outputs/Fig4_联合劣势严重程度_正式版/data/d_denominators.csv'],
  ['联合分解试验','Outputs/Fig4_联合分解试验/Fig4_配对城市联合分解.xlsx｜配对城市等权汇总、配对城市Bootstrap'],
  ['条件概率试验','Outputs/Fig4_条件概率分析试验/条件概率结果.xlsx｜全配对逐指标有效'],
  ['Fig. 4d 条件结果','Outputs/Fig4_联合劣势严重程度_正式版/data/d_summary.csv｜共同有效、双重极端'],
  ['配对样本规则','349 城对双重极端与低绿高 LST 使用相同的两个正分母，保留事件为零的城市。'],
  ['补算 Bootstrap','排序 city_uid 后按城市配对等概率有放回抽样 5,000 次，种子 42，2.5% 和 97.5% 分位。'],
  ['两份归档区间','同一 349 城点估计一致。区间各自按原工作簿列示。'],
  ['精度','人口为原始修正栅格人数估计的聚合值，存储保留小数。百分比和百分点为 0–100 尺度。'],
];
diag.getRange('B11:F11').format.fill = '#E9EFF4';
diag.getRange('B11:F11').format.font.bold = true;
workbook.recalculate();
const target = process.env.STUDY_WORKBOOK_OUTPUT;
if (!target) throw new Error('Set STUDY_WORKBOOK_OUTPUT to an isolated output path');
await (await SpreadsheetFile.exportXlsx(workbook)).save(target);
await rm(target + '.inspect.ndjson', { force: true });
console.log(target);
