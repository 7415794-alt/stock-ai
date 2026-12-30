# 금액형 후보 실험 리포트 (2026-12-30 17:37)

- 호출 3544회 · 실패 0 · 한도도달 False · 266초
- 수집 행: {'amt_fin': 36887, 'amt_rights': 1705, 'amt_major': 22126, 'amt_audit': 7762, 'amt_div': 399, 'amt_pledge': 356, 'amt_rights_doc': 1752, 'amt_ins_hist': 10216}
- 커서(종목 진행): {'fin_done_codes': 2667, 'rights_cursor_done': 2667, 'major_cursor_done': 2667, 'audit_cursor_done': 1350} / 전체 2667종목

## 선별 검증 (단독 AUC, 채택 근거 아님)

- recv_growth_gap: {'n': 803, 'codes': 803, 'auc_1d': 0.5138, 'auc_5d': 0.5076, 'top20_hit_5d': 0.3913, 'base_hit_5d': 0.4359}
- inv_growth_gap: {'n': 1128, 'codes': 1128, 'auc_1d': 0.4996, 'auc_5d': 0.4948, 'top20_hit_5d': 0.3805, 'base_hit_5d': 0.4291}
- adv_growth_gap: {'n': 331, 'codes': 331, 'auc_1d': 0.4812, 'auc_5d': 0.5285, 'top20_hit_5d': 0.403, 'base_hit_5d': 0.4139}
- recv_asset: {'n': 1886, 'codes': 984, 'auc_1d': 0.4988, 'auc_5d': 0.4881, 'top20_hit_5d': 0.3228, 'base_hit_5d': 0.3674}
- adv_asset: {'n': 837, 'codes': 457, 'auc_1d': 0.493, 'auc_5d': 0.5177, 'top20_hit_5d': 0.3571, 'base_hit_5d': 0.3524}
- div_yield_rep: {'n': 379, 'codes': 250, 'auc_1d': 0.5027, 'auc_5d': 0.5678, 'top20_hit_5d': 0.5921, 'base_hit_5d': 0.4617}
- pledge_ratio_total: {'n': 251, 'codes': 69, 'auc_1d': 0.5709, 'auc_5d': 0.5349, 'top20_hit_5d': 0.4706, 'base_hit_5d': 0.4143}
- rights_dilution: {'n': 1164, 'codes': 527, 'auc_1d': 0.499, 'auc_5d': 0.49, 'top20_hit_5d': 0.3734, 'base_hit_5d': 0.4192}
- rights_discount: {'n': 578, 'codes': 361, 'auc_1d': 0.5056, 'auc_5d': 0.4912, 'top20_hit_5d': 0.4714, 'base_hit_5d': 0.4533}
- major_ctr_rate: {'n': 10180, 'codes': 1195, 'auc_1d': 0.4868, 'auc_5d': 0.5001, 'top20_hit_5d': 0.435, 'base_hit_5d': 0.455}
- audit_nonclean: {'n': 7260, 'codes': 2417, 'auc_1d': 0.4825, 'auc_5d': 0.5155, 'top20_hit_5d': 0.439, 'base_hit_5d': 0.4032}
