#!/usr/bin/env python3
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

ROOT = Path('./research')
BASE = ROOT/'postprocessed_20261026/turn_subtype_recovery'
OUT = BASE/'nondeferred_goal_registration_20261118_v1'
FIX = BASE/'v59_metric_definition_repair_20261118_v2'
SRC = BASE/'nondeferred_source_followup_20261118_v1'
DOC = ROOT/'docs/manuscripts/submission/review/PROJECT_LEAD_DECISIONS.md'
OUT.mkdir(exist_ok=False)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')

fix = json.loads((FIX/'verification.json').read_text())
summary = json.loads((SRC/'summary.json').read_text())
assert fix['status'] == 'PASS_TECHNICAL_DEFINITION_CHECKS_ONLY'
assert summary['evidence_mismatches'] == 0
attempts = json.loads((SRC/'u6_bounded_retrieval_attempts.json').read_text())
old_u6 = json.loads((BASE/'u6_official_supplement_refresh_20261116_v1/receipt.json').read_text())
publisher = attempts[0]
assert publisher['state'] == 'ZIP_CRC_VERIFIED'
assert publisher['sha256'] == old_u6['nested_archives'][0]['sha256']
with zipfile.ZipFile(SRC/'u6_bounded_response_0.bin') as z:
    actual_members = {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
old_members = {r['name']:r['sha256'] for r in old_u6['nested_archives'][0]['members']}
assert actual_members == old_members
dump(SRC/'u6_source_classification.json', dict(publisher_archive_identical_to_retained_official_archive=True,
     archive_sha256=publisher['sha256'], member_hashes=actual_members,
     missing_originals=[f'Table S{i}' for i in range(1,8)]+[f'Dataset S{i}' for i in range(1,4)],
     interpretation='Direct publisher ZIP contains only the same three retained files; no new originals recovered.',
     global_absence_proven=False, author_contacted=False))
initial_path = SRC/'u6_retrieval_attempts.json'
initial = json.loads(initial_path.read_text()) if initial_path.exists() else []
dump(SRC/'u6_interruption_record_correction.json',dict(
     supersedes=str(SRC/'u6_initial_interruption.json'),
     correction='Initial publisher request completed before termination; the initial process was interrupted before the full two-request workflow completed. The first-response receipt was found on final readback.',
     initial_saved_receipts=len(initial), initial_receipt_sha256=sha(initial_path) if initial_path.exists() else None,
     failed_or_partial_responses_retained=True))
current_runner = ROOT/'homologous_structure_ceiling/stage_e_controlled_train.py'
dump(SRC/'current_runner_direct_check.json',dict(path=str(current_runner),sha256=sha(current_runner),
     expected_historical_sha256='79aca8ff888f88e80749a3723a9f12316f872e44f005a9d75a2bed01695ce17d',
     exact_match=sha(current_runner)=='79aca8ff888f88e80749a3723a9f12316f872e44f005a9d75a2bed01695ce17d'))

prior = BASE/'u1_u8_technical_requirement_audit_20261116_v1/technical_requirement_matrix.tsv'
rows = list(csv.DictReader(prior.open(),delimiter='\t'))
for row in rows:
    identity = row['requirement_id']
    row['20261118_scope'] = 'DEFERRED_USER_ASTRA' if identity.startswith(('U2.','U3.','U5.','U8.','X.')) else 'NONDEFERRED_TECHNICAL'
    row['20261118_update'] = 'Historical progress retained; no work in deferred category this turn.' if row['20261118_scope']=='DEFERRED_USER_ASTRA' else 'Registered evidence file hashes unchanged on current readback.'
    if identity.startswith('U6.'):
        row['20261118_update'] = 'Publisher ZIP CRC and member hashes verified; identical three retained files; required originals remain missing.'
    elif identity == 'U7.limit1':
        row['20261118_update'] = '7393 source hashes checked in bounded search; no exact runner found. Current canonical runner also differs. Historical identity remains unknown.'
rows.append(dict(requirement_id='V59.repair',requirement='固定反例按现稿MCC及Qseg公式修正',
     technical_status='VERIFIED_TECHNICAL_VERSIONED_REPAIR',evidence_paths=str(FIX/'verification.json'),
     evidence_sha256=sha(FIX/'verification.json'),observed_result='593 matrix +115247 context checks; retained scorer 154 Qseg +593 Qinf checks',
     remaining_or_unlock='Final scientific review and adoption deferred to Astra; old V1 HOLD retained.',
     scientific_acceptance='not_assessed',**{'20261118_scope':'NONDEFERRED_TECHNICAL','20261118_update':'New V2 stored separately; old script and JSON unchanged.'}))
with (OUT/'current_requirement_matrix.tsv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t'); w.writeheader(); w.writerows(rows)

text = '''# 实验执行进展 · 2026-11-18

已按最新要求完成本轮可执行的指标实现修复和有界来源补证；完整实验目标尚未完成。

## 本轮结果

- V59另存修正版，MCC使用稿件的协方差多分类公式；Qseg使用连续有效位置内、左邻优先的互惠上下文规则。原程序和原JSON哈希不变。
- 13个旧固定输入逐项保留对照。593个混淆矩阵和115,247个上下文／掩码检查通过；与项目现用评分函数交叉核对154个Qseg、593个Qinf检查均一致。
- 旧矩阵的MCC由0.684210526改为0.686198475；HHHH／THHH的Qseg由0.5625改为0.75。稀疏但有两个有效类别的完美预测MCC为1，不能因缺少其他类别强制缺失。
- 旧反例中“独立边际”“空类别”“位置排列”“边界偏移”等名称不完全由输入支持，已逐项注明，并补充真实固定检查。旧V1的HOLD不改成PASS，修正版仅通过技术公式核验。
- U1／U4／U6／U7所引用19份登记证据文件哈希全部一致。已有173家族原评分回放和分母核对结果保留。
- Stage E按历史哈希核对7,393个来源文件，未找到精确原脚本；当前标准路径的脚本哈希也不同。检索有范围及时间上限，不能据此断言原件不存在。
- 从出版社直链取得Ho2021补充ZIP并通过CRC及成员哈希核对，与已存官方包完全相同，仅有Data_S1.pdf、Figure_A1.png、Figure_S1.pdf。Tables S1–S7及Datasets S1–S3仍未取得。Europe PMC本次下载未完整完成，部分响应和失败回执保留。

## 暂缓与缺失

日期受控MSA及成员日期分析（U2／U3）、独立队列及前瞻性研究（U5／U8）、种子数与消融设计、最终科学审查均等待用户切换到Astra。此前Astra执行成果保留，本轮不沿用此前解除等待条件的记录。

仍缺：原在线MSA数据库快照、WP07历史随机表原字节、Stage E历史执行源码身份、ESMFold历史metadata／权重／环境身份、Ho2021所列附件原件。这些来源缺口没有被代码检查或新版本修复关闭。没有重训、正式新预测、修改主稿效应、发信、公开、投稿或签署。

## 服务器交付入口

- 修复与旧新对照：`./research/postprocessed_20261026/turn_subtype_recovery/v59_metric_definition_repair_20261118_v2/`
- 来源检查：`./research/postprocessed_20261026/turn_subtype_recovery/nondeferred_source_followup_20261118_v1/`
- 当前任务表、文档前像及交付哈希：`./research/postprocessed_20261026/turn_subtype_recovery/nondeferred_goal_registration_20261118_v1/`
- 当前计划：`./research/docs/manuscripts/submission/review/PROJECT_LEAD_DECISIONS.md`

技术核验完成不代表负责人科学接受；完整goal保持未完成。
'''
(OUT/'EXPERIMENT_PROGRESS_20261118.md').write_text(text)
before = DOC.read_bytes()
(OUT/'PROJECT_LEAD_DECISIONS.before.md').write_bytes(before)
marker = '<!-- CURRENT_NONDEFERRED_GOAL_20261118 -->'
assert marker.encode() not in before
block = '''<!-- CURRENT_NONDEFERRED_GOAL_20261118 -->
## 当前用户执行范围及新增技术结果 · 2026-11-18（北京时间）

本轮以用户最新goal为准：日期受控MSA及成员日期分析、独立队列／前瞻性研究、种子数与消融设计、最终科学审查等待用户切换到Astra。下方2026-11-16“ A stra已启动／等待条件解除”记录仅保留其历史时点含义，不解除本轮暂缓；既有实物成果完整保留。其余实验／来源补证按已授权范围推进。

V59已另存按现稿定义的V2修复：多分类MCC改用协方差公式，Qseg按连续有效位置内的互惠上下文加分和左邻优先规则实现。13个旧输入逐项对照保留；593个混淆矩阵及115,247个上下文／掩码检查通过，另与现用评分函数核对154个Qseg及593个Qinf检查一致。原MCC例0.684210526变为0.686198475，HHHH／THHH的Qseg由0.5625变为0.75；旧例命名与实际性质不符处逐项登记。旧程序与旧JSON哈希不变，旧V1的HOLD保持；V2只记技术公式核验通过，最终科学审查及采用继续暂缓，未修改稿件估计。

U1／U4／U6／U7的19份登记证据哈希本轮回读一致。Stage E有界检索7,393个源码文件未找到记录哈希，当前标准路径脚本也不同；历史执行身份继续unknown。Ho2021出版社直链ZIP已取得，CRC和全部成员哈希与既存官方包一致，仅Data S1及两份图；Tables S1–S7／Datasets S1–S3仍缺。网络未完成请求与部分响应保留，不将失败或未检出解释为全局不存在。首次网络中断说明经最终回读发现首请求已完成，修正回执另存并保留原记录。

交付位于`postprocessed_20261026/turn_subtype_recovery/v59_metric_definition_repair_20261118_v2/`、`nondeferred_source_followup_20261118_v1/`及`nondeferred_goal_registration_20261118_v1/`。后者包含逐项任务表、报告、文档前像与哈希清单。原数据库快照、WP07历史原字节及U7来源缺口仍开放；完整goal未完成，未发信、公开、投稿、签署或代行科学接受。
<!-- END_CURRENT_NONDEFERRED_GOAL_20261118 -->

'''.replace(' A stra','Astra')
after = block.encode()+before
assert DOC.read_bytes() == before, 'Concurrent document change; abort rather than overwrite.'
temporary = DOC.with_name(DOC.name+'.20261118.tmp')
temporary.write_bytes(after)
assert DOC.read_bytes() == before, 'Concurrent document change; abort rather than overwrite.'
os.replace(temporary,DOC)
dump(OUT/'registration.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
     document_before_sha256=hashlib.sha256(before).hexdigest(), document_after_sha256=sha(DOC),
     requirement_rows=len(rows), scientific_acceptance=False, full_goal_complete=False,
     deferred_user_categories_executed=False, document_prior_bytes_preserved=DOC.read_bytes().endswith(before)))
files = [p for folder in (FIX,SRC,OUT) for p in folder.iterdir() if p.is_file()]
files += [ROOT/'scripts'/name for name in ('metric_definition_repair_v59_20261118.py',
    'verify_metric_repair_v59_20261118.py','nondeferred_source_followup_20261118.py',
    'u6_bounded_fetch_20261118.py','register_nondeferred_progress_20261118.py')]
dump(OUT/'delivery_hashes.json',[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in files])
print((OUT/'registration.json').read_text())
