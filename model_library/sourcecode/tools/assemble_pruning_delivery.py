#!/usr/bin/env python3
"""Verify the self-contained 50-model delivery and regenerate its report."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'model_library/pruning_models_final_20260831'
NAMES = {'vgg19_ssd': 'VGG19 + SSD', 'resnet50_ssd': 'ResNet50 + SSD',
         'yolo26_native': 'YOLO26 Native', 'yolo26_mnv4': 'MobileNetV4 + YOLO26',
         'yolo26_effv2s': 'EfficientNetV2-S + YOLO26'}
KEYS = ['AP50_95', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large',
        'AR_max1', 'AR_max10', 'AR_max100', 'AR_small', 'AR_medium', 'AR_large',
        'images', 'ground_truth_boxes', 'detections']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_delivery():
    """Never read deleted source portfolios or rewrite immutable record JSON."""
    manifest = read(OUT / 'manifest.json')
    rows = manifest['models']
    if len(rows) != 50 or {r['model_id'] for r in rows} != set(NAMES):
        raise ValueError('Expected all five families and exactly 50 delivered models')
    for family in NAMES:
        if sorted(r['level'] for r in rows if r['model_id'] == family) != list(range(10)):
            raise ValueError(f'Missing or duplicate levels: {family}')
    expected_weights = {r['checkpoint']['path'] for r in rows}
    if {str(p.relative_to(OUT)) for p in (OUT / 'models').glob('*.pt')} != expected_weights:
        raise ValueError('Weight directory does not match the 50-model manifest')
    for row in rows:
        directory = OUT / 'validation' / f"{row['model_id']}__p{row['level']:02d}"
        for entry in [row['checkpoint']] + row['artifacts']:
            path = OUT / entry['path']
            if not path.is_file() or sha(path) != entry['sha256']:
                raise ValueError(f'Missing or changed delivery artifact: {path}')
        metrics = read(directory / 'metrics.json')
        if metrics != row['metrics'] or set(metrics) != set(KEYS):
            raise ValueError(f'Metrics mismatch: {directory}')
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError(f'Non-finite metrics: {directory}')
        if metrics['images'] != 16473 or metrics['ground_truth_boxes'] != 121644:
            raise ValueError(f'Incomplete canonical val: {directory}')
        if read(directory / 'record.json') != row:
            raise ValueError(f'Delivery record differs from manifest: {directory}')
    return rows


def main():
    rows = verify_delivery()
    yolo_rows = [r for r in rows if r['model_id'].startswith('yolo26_')]
    index = {
        'active_portfolio': 'pruning_models_final_20260831',
        'weights_directory': 'pruning_models_final_20260831/models',
        'verified_model_index': 'pruning_models_final_20260831/manifest.json',
        'verified_model_index_scope': 'all 50 models; filter the three model_ids below',
        'model_ids': ['yolo26_native', 'yolo26_mnv4', 'yolo26_effv2s'],
        'actual_models': 30, 'source_version': 'V3 raw, no fine-tuning',
        'source_portfolios_removed': True,
        'models': [dict(model_id=r['model_id'], level=r['level'],
                        checkpoint=r['checkpoint']['path'], checkpoint_sha256=r['checkpoint']['sha256'],
                        validation=f"validation/{r['model_id']}__p{r['level']:02d}",
                        metrics=r['metrics']) for r in yolo_rows],
    }
    (ROOT / 'model_library/runtime/current_yolo_models.json').write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + '\n')
    report(rows)
    print('Verified all 50 weights and full-val artifacts; reports refreshed without source portfolios.')


def report(models):
    lines = ['# 五组模型剪枝实验数据', '',
             '共五张表，每组一张。顶部为指标列，从AP50开始；左侧为P00–P09模型（点击可打开权重），每个模型一行。P00是原始模型，其余为剪枝模型。', '',
             '共50档：5个原始副本＋45个剪枝模型，全部权重统一放在下方归档的models目录。VGG19保持原结果，ResNet50使用本次V2无微调重剪，三组YOLO使用V3版本。', '',
             '固定原始UA-DETRAC val：每档16,473张图像、121,644个GT。SSD输入416，YOLO输入640；score=0.001，ignored IoA=0.5，COCO IoU=0.50:0.95、maxDets=100。AP/AR按0–1原值记录，科学计数法的小数不等于零。', '',
             '**精度说明：ResNet50本轮P01–P09减少0.50%–30.00% MAC，全部通过AP50:95≥0.10且AR100≥0.20；新旧P编号不代表相同剪枝比例。VGG19 P09 AP50:95低于0.10，保留真实低精度结果。三组YOLO均通过上述门槛，MNV4和EfficientNetV2-S仍主要覆盖中高精度区。**', '',
             '[全部模型与验证文件](model_library/pruning_models_final_20260831/README.md) · [来源及SHA256清单](model_library/pruning_models_final_20260831/manifest.json)。原始来源权重未改动；统一目录中的旧版ResNet已删除。', '']
    lines += ['统一目录仅保留当前50档，旧版ResNet交付副本已按要求删除。P00–P09即P0–P9。', '']
    metric_order = ['AP50', 'AP50_95', 'AP75', 'AP_small', 'AP_medium', 'AP_large',
                    'AR_max1', 'AR_max10', 'AR_max100', 'AR_small', 'AR_medium', 'AR_large',
                    'images', 'ground_truth_boxes', 'detections']
    for family, name in NAMES.items():
        rows = sorted([m for m in models if m['model_id'] == family], key=lambda m: m['level'])
        headers = ['AP50:95' if k == 'AP50_95' else k for k in metric_order]
        headers += ['参数量', 'GMAC', 'MAC降幅', '输入尺寸', '验证batch', '精度标注', '完整记录']
        lines += [f'## {name}', '', '| 模型/权重 | ' + ' | '.join(headers) + ' |',
                  '|---|' + '---:|' * (len(headers) - 2) + '---|---|']
        for m in rows:
            weight = (OUT / m['checkpoint']['path']).relative_to(ROOT)
            record = (OUT / 'validation' / (family + '__p' + format(m['level'], '02d')) / 'record.json').relative_to(ROOT)
            values = [str(m['metrics'][k]) if k in KEYS[12:] else format(m['metrics'][k], '.8g') for k in metric_order]
            values += [f"{m['parameters']:,}", f"{m['macs']/1e9:.6f}",
                       f"{(1-m['macs']/rows[0]['macs'])*100:.2f}%", str(m['input_size']),
                       str(m['batch_size']), m['quality_note'], f'[JSON]({record})']
            lines.append(f"| [{name} P{m['level']:02d}]({weight}) | " + ' | '.join(values) + ' |')
        lines.append('')
    lines += ['这是PyTorch完整val结果，不是TensorRT FP16/FP32引擎实验。ResNet V2和YOLO V3严格FP32、关闭TF32；VGG19各档实际执行配置保留在完整记录中。MAC按各自输入统计，不含BN、池化、逐元素、解码和NMS，不能直接等同于设备延迟。', '',
              '完整val参与候选验收，不是独立测试集。每档15项指标的完整小数精度以及GT、预测框在对应验证目录中保留。本次将已完成的ResNet重剪结果纳入统一归档，其他四组的权重与指标不变，没有重新评测或改写指标。', '']
    target = ROOT / '实验数据.md'
    target.write_text('\n'.join(lines))
    (OUT / 'README.md').write_text('# 五组剪枝模型统一归档\n\n当前50份权重统一位于models/：每组P0–P9，5个原始副本＋45个剪枝模型。VGG19原版本、ResNet50 V2无微调重剪、三组YOLO V3。\n\n- [根目录实验数据](../../实验数据.md)\n- [全部50份权重](models/)\n- [完整验证数据](validation/)\n- [来源及哈希清单](manifest.json)\n\nResNet50当前9份剪枝模型均通过完整val门槛；VGG19仍保留低精度实验档。旧版ResNet统一归档已删除。不是TensorRT引擎库，第一轮剪枝、ResNet V2、YOLO V2/V3来源目录已清理；必要来源清单保留在runtime/records/completed_experiments，源路径仅作历史追溯。\n')
    index = ['# 当前50份模型权重', '', '每组P0–P9；P0为原始副本，其余为剪枝模型。文件名使用P00–P09补零编号。', '',
             '| 模型 | ' + ' | '.join(f'P{i}' for i in range(10)) + ' |', '|---|' + '---|' * 10]
    for family, name in NAMES.items():
        rows = sorted((m for m in models if m['model_id'] == family), key=lambda m:m['level'])
        index.append('| ' + name + ' | ' + ' | '.join(f"[P{m['level']}]({Path(m['checkpoint']['path']).name})" for m in rows) + ' |')
    index += ['', '[根目录实验数据](../../../实验数据.md) · [SHA256清单](../manifest.json)', '']
    index += ['## 对应推理脚本（每个入口覆盖本组P0–P9）', '',
              '| 权重组 | sourcecode 内推理入口 | 输入 |', '|---|---|---:|']
    for number, (family, name) in enumerate(NAMES.items(), 1):
        folder = f'v{number}_{family}'
        index.append(f'| {name} P0–P9 | [{folder}/infer.py](../../sourcecode/{folder}/infer.py) | {416 if family.endswith("_ssd") else 640} |')
    index += ['', '在仓库根目录执行，例如加载ResNet50 P9：', '', '```bash',
              'python model_library/sourcecode/v2_resnet50_ssd/infer.py --level 9 --image /absolute/path/image.jpg --device cpu --output model_library/logs/predictions/resnet_p09.json',
              '```', '',
              '`--level 0` 为原始副本，1–9为剪枝档；默认0。五个入口均先核对本清单SHA256，再加载对应完整模型。不要用原始网络的固定通道数重建剪枝权重。', '',
              '也可用 `--checkpoint` 指定本地权重；本清单以外的可信文件必须同时传 `--sha256`。只加载已知可信来源的PyTorch文件。', '',
              '输出为原图像素坐标xyxy、置信度和vehicle标签1。默认阈值0.25；单图无检测框可能是正常结果，不等同完整val精度。输出文件不能已存在。', '',
              '[源码与依赖说明](../../sourcecode/README.md) · [训练配置](../../runtime/README.md) · [日志](../../logs/README.md)', '']
    (OUT / 'models/README.md').write_text('\n'.join(index))


if __name__ == '__main__':
    main()
