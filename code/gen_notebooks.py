"""
生成男子和女子比赛预测的 ipynb 文件
"""
import json
import os

def make_cell(cell_type, source, outputs=None):
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": source if isinstance(source, list) else [source]
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = outputs or []
    return cell

def make_md(text):
    return make_cell("markdown", text)

def make_code(text):
    return make_cell("code", text)

def save_notebook(cells, filepath):
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (pytorch)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {"name": "python", "version": "3.10.0"}
        },
        "cells": cells
    }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Saved: {filepath}")


# ====================================================================
# 男子比赛 notebook
# ====================================================================
men_cells = []

men_cells.append(make_md("# NCAA 男子篮球疯狂三月 - 完整预测流程\n"
    "数据范围：2003-2026赛季 | 训练标签：NCAA锦标赛历史结果\n"
    "修复内容：last10 DateOrder bug、排名数据缺失、加入5折交叉验证"))

men_cells.append(make_code(
"import pandas as pd\n"
"import numpy as np\n"
"import lightgbm as lgb\n"
"from sklearn.model_selection import StratifiedKFold\n"
"from sklearn.metrics import roc_auc_score\n"
"import warnings\n"
"warnings.filterwarnings('ignore')\n"
"\n"
"base = 'C:\\\\Users\\\\86155\\\\Desktop\\\\kaggle\\\\march-machine-learning-mania-2026'\n"
"data_path = base + '\\\\data\\\\'\n"
"out_path = base + '\\\\output\\\\'\n"
"print('环境准备完成')"
))

men_cells.append(make_md("## 1. 加载数据"))

men_cells.append(make_code(
"df_MTeams = pd.read_csv(data_path+'MTeams.csv')\n"
"df_MNCAATourneySeeds = pd.read_csv(data_path+'MNCAATourneySeeds.csv')\n"
"df_MRegularSeasonCompactResults = pd.read_csv(data_path+'MRegularSeasonCompactResults.csv')\n"
"df_MNCAATourneyCompactResults = pd.read_csv(data_path+'MNCAATourneyCompactResults.csv')\n"
"df_MRegularSeasonDetailedResults = pd.read_csv(data_path+'MRegularSeasonDetailedResults.csv')\n"
"df_MMasseyOrdinals = pd.read_csv(data_path+'MMasseyOrdinals.csv')\n"
"df_MTeamCoaches = pd.read_csv(data_path+'MTeamCoaches.csv')\n"
"df_MTeamConferences = pd.read_csv(data_path+'MTeamConferences.csv')\n"
"df_SubmissionStage1 = pd.read_csv(data_path+'SampleSubmissionStage1.csv')\n"
"df_SubmissionStage2 = pd.read_csv(data_path+'SampleSubmissionStage2.csv')\n"
"\n"
"df_summary9 = pd.read_csv(out_path+'Mteam_regular_season_summary9.csv')\n"
"df_summary9 = df_summary9[df_summary9['Season'] >= 2003].copy()\n"
"\n"
"print(f'summary9: {len(df_summary9)} 行, 赛季 {df_summary9[\"Season\"].min()}-{df_summary9[\"Season\"].max()}')"
))

men_cells.append(make_md("## 2. 构建详细技术统计特征 → summary10\n"
    "从常规赛详细数据中提取投篮/三分/罚球命中率、场均助攻、场均失误"))

men_cells.append(make_code(
"df_detail = df_MRegularSeasonDetailedResults.copy()\n"
"\n"
"win_df = df_detail[['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO']].copy()\n"
"win_df.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']\n"
"\n"
"lose_df = df_detail[['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO']].copy()\n"
"lose_df.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']\n"
"\n"
"team_game_stats = pd.concat([win_df, lose_df], ignore_index=True)\n"
"team_agg = team_game_stats.groupby(['Season','TeamID']).agg({\n"
"    'FGM':'sum','FGA':'sum','FGM3':'sum','FGA3':'sum',\n"
"    'FTM':'sum','FTA':'sum','Ast':'sum','TO':'sum'\n"
"}).reset_index()\n"
"\n"
"games = df_summary9[['Season','TeamID','total_games']].copy()\n"
"team_agg = team_agg.merge(games, on=['Season','TeamID'], how='left')\n"
"\n"
"team_agg['fg_pct'] = team_agg['FGM'] / team_agg['FGA'].replace(0, np.nan)\n"
"team_agg['fg3_pct'] = team_agg['FGM3'] / team_agg['FGA3'].replace(0, np.nan)\n"
"team_agg['ft_pct'] = team_agg['FTM'] / team_agg['FTA'].replace(0, np.nan)\n"
"team_agg['ast_per_game'] = team_agg['Ast'] / team_agg['total_games']\n"
"team_agg['to_per_game'] = team_agg['TO'] / team_agg['total_games']\n"
"\n"
"new_features = team_agg[['Season','TeamID','fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game']].copy()\n"
"summary10 = df_summary9.merge(new_features, on=['Season','TeamID'], how='left').fillna(0)\n"
"print(f'summary10 构建完成，列数: {len(summary10.columns)}')"
))

men_cells.append(make_md("## 3. 构建最近10场状态特征 → summary11\n"
    "【修复】在拆分时就带上 DayNum，避免 concat 后 index 错位导致 DateOrder 赋值错误"))

men_cells.append(make_code(
"win_cols = ['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO','WScore','LScore','DayNum']\n"
"lose_cols = ['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO','LScore','WScore','DayNum']\n"
"\n"
"df_win = df_detail[win_cols].copy()\n"
"df_win.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']\n"
"\n"
"df_lose = df_detail[lose_cols].copy()\n"
"df_lose.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']\n"
"\n"
"df_games = pd.concat([df_win, df_lose], ignore_index=True)\n"
"df_games = df_games.sort_values(['Season','TeamID','DayNum']).reset_index(drop=True)\n"
"last10 = df_games.groupby(['Season','TeamID']).tail(10).copy()\n"
"\n"
"last10_agg = last10.groupby(['Season','TeamID']).agg(\n"
"    last10_games=('Points','count'),\n"
"    last10_wins=('Points', lambda x: (x > 0).sum()),\n"
"    last10_points=('Points','sum'),\n"
"    last10_opp_points=('OppPoints','sum'),\n"
"    last10_fgm=('FGM','sum'), last10_fga=('FGA','sum'),\n"
"    last10_fgm3=('FGM3','sum'), last10_fga3=('FGA3','sum'),\n"
"    last10_ftm=('FTM','sum'), last10_fta=('FTA','sum'),\n"
"    last10_ast=('Ast','sum'), last10_to=('TO','sum'),\n"
").reset_index()\n"
"\n"
"g = last10_agg['last10_games']\n"
"last10_agg['last10_win_rate'] = last10_agg['last10_wins'] / g\n"
"last10_agg['last10_avg_points'] = last10_agg['last10_points'] / g\n"
"last10_agg['last10_avg_opp_points'] = last10_agg['last10_opp_points'] / g\n"
"last10_agg['last10_avg_point_diff'] = (last10_agg['last10_points'] - last10_agg['last10_opp_points']) / g\n"
"last10_agg['last10_fg_pct'] = last10_agg['last10_fgm'] / last10_agg['last10_fga'].replace(0, np.nan)\n"
"last10_agg['last10_fg3_pct'] = last10_agg['last10_fgm3'] / last10_agg['last10_fga3'].replace(0, np.nan)\n"
"last10_agg['last10_ft_pct'] = last10_agg['last10_ftm'] / last10_agg['last10_fta'].replace(0, np.nan)\n"
"last10_agg['last10_ast_per_game'] = last10_agg['last10_ast'] / g\n"
"last10_agg['last10_to_per_game'] = last10_agg['last10_to'] / g\n"
"\n"
"new_feats = last10_agg[['Season','TeamID',\n"
"    'last10_win_rate','last10_avg_points','last10_avg_opp_points','last10_avg_point_diff',\n"
"    'last10_fg_pct','last10_fg3_pct','last10_ft_pct','last10_ast_per_game','last10_to_per_game'\n"
"]].fillna(0)\n"
"\n"
"summary11 = summary10.merge(new_feats, on=['Season','TeamID'], how='left').fillna(0)\n"
"print(f'summary11 构建完成，列数: {len(summary11.columns)}')"
))

men_cells.append(make_md("## 4. 构建排名特征 → summary12\n"
    "从 MasseyOrdinals 取赛季中后期（DayNum>50）的各体系最后一次排名，再取平均\n"
    "空值填充为400（表示无排名）"))

men_cells.append(make_code(
"df_rank = df_MMasseyOrdinals.copy()\n"
"df_rank_filtered = df_rank[df_rank['RankingDayNum'] > 50].copy()\n"
"df_rank_last = df_rank_filtered.sort_values('RankingDayNum').groupby(\n"
"    ['Season','TeamID','SystemName']\n"
").last().reset_index()\n"
"season_rank = df_rank_last.groupby(['Season','TeamID'])['OrdinalRank'].agg(\n"
"    season_avg_rank='mean'\n"
").reset_index()\n"
"\n"
"summary12 = summary11.merge(season_rank, on=['Season','TeamID'], how='left')\n"
"null_cnt = summary12['season_avg_rank'].isnull().sum()\n"
"summary12['season_avg_rank'] = summary12['season_avg_rank'].fillna(400)\n"
"print(f'summary12: {len(summary12.columns)} 列, 无排名: {null_cnt} ({null_cnt/len(summary12)*100:.1f}%)')"
))

men_cells.append(make_md("## 5. 构建训练数据集\n"
    "每场NCAA锦标赛比赛生成2个样本（正/反对称对），保证预测对称性\n"
    "特征 = Team1全部特征 + Team2全部特征 + 差值特征"))

men_cells.append(make_code(
"feat_cols = [\n"
"    'win_rate','avg_points','avg_opp_points','avg_point_diff',\n"
"    'Seed','conference_strength','coach_strength',\n"
"    'played_ncaa','recent_3year_ncaa_win_rate',\n"
"    'fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game',\n"
"    'last10_win_rate','last10_avg_points','last10_avg_opp_points',\n"
"    'last10_avg_point_diff','last10_fg_pct','last10_fg3_pct',\n"
"    'last10_ft_pct','last10_ast_per_game','last10_to_per_game',\n"
"    'season_avg_rank'\n"
"]\n"
"\n"
"feat_dict = {}\n"
"for _, row in summary12.iterrows():\n"
"    key = (int(row['Season']), int(row['TeamID']))\n"
"    feat_dict[key] = row[feat_cols].values.astype(np.float32)\n"
"\n"
"diff_indices = [0, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 23]\n"
"diff_names = ['win_rate_diff','point_diff_diff','seed_diff','conf_str_diff',\n"
"              'ncaa_cnt_diff','ncaa_win_rate_diff','fg_pct_diff','fg3_pct_diff',\n"
"              'ft_pct_diff','ast_diff','to_diff','rank_diff']\n"
"\n"
"df_tourney = df_MNCAATourneyCompactResults.copy()\n"
"train_samples = []\n"
"for _, row in df_tourney.iterrows():\n"
"    season, wteam, lteam = int(row['Season']), int(row['WTeamID']), int(row['LTeamID'])\n"
"    key_w, key_l = (season, wteam), (season, lteam)\n"
"    if key_w not in feat_dict or key_l not in feat_dict:\n"
"        continue\n"
"    f_w, f_l = feat_dict[key_w], feat_dict[key_l]\n"
"    diffs_w = [f_w[i] - f_l[i] for i in diff_indices]\n"
"    train_samples.append(list(f_w) + list(f_l) + diffs_w + [1])\n"
"    train_samples.append(list(f_l) + list(f_w) + [-d for d in diffs_w] + [0])\n"
"\n"
"t1_cols = [f'Team1_{c}' for c in feat_cols]\n"
"t2_cols = [f'Team2_{c}' for c in feat_cols]\n"
"df_train = pd.DataFrame(train_samples, columns=t1_cols + t2_cols + diff_names + ['y'])\n"
"print(f'训练样本: {len(df_train)} 条, 特征: {len(df_train.columns)-1} 维')"
))

men_cells.append(make_md("## 6. LGBM 5折交叉验证训练\n"
    "使用 StratifiedKFold 保证每折正负样本比例一致\n"
    "5个模型取平均预测，提升鲁棒性"))

men_cells.append(make_code(
"X = df_train.drop('y', axis=1)\n"
"y = df_train['y']\n"
"\n"
"skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
"auc_scores, models = [], []\n"
"\n"
"for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):\n"
"    model = lgb.LGBMClassifier(\n"
"        n_estimators=500, learning_rate=0.03, max_depth=6, num_leaves=31,\n"
"        reg_alpha=0.5, reg_lambda=1.0, subsample=0.8, colsample_bytree=0.8,\n"
"        min_child_samples=20, random_state=42, verbosity=-1\n"
"    )\n"
"    model.fit(\n"
"        X.iloc[train_idx], y.iloc[train_idx],\n"
"        eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],\n"
"        eval_metric='auc',\n"
"        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)]\n"
"    )\n"
"    auc = roc_auc_score(y.iloc[val_idx], model.predict_proba(X.iloc[val_idx])[:,1])\n"
"    auc_scores.append(auc)\n"
"    models.append(model)\n"
"    print(f'  Fold {fold+1}: AUC = {auc:.4f} (best iter: {model.best_iteration_})')\n"
"\n"
"print(f'\\n平均 AUC: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}')\n"
"\n"
"importance = pd.DataFrame({'feature': X.columns, 'importance': models[-1].feature_importances_})\n"
"importance = importance.sort_values('importance', ascending=False)\n"
"print('\\nTop 15 特征重要性:')\n"
"print(importance.head(15).to_string(index=False))"
))

men_cells.append(make_md("## 7. 生成男子预测提交文件\n"
    "使用向量化操作批量预测，避免逐行遍历（519k 条仅需约 2.5 秒）"))

men_cells.append(make_code(
"import time\n"
"\n"
"def predict_vectorized(sub_df, feat_dict, models, feat_cols, diff_indices):\n"
"    ids = sub_df['ID'].str.split('_', expand=True)\n"
"    seasons = ids[0].astype(int).values\n"
"    team1s = ids[1].astype(int).values\n"
"    team2s = ids[2].astype(int).values\n"
"    n = len(sub_df)\n"
"    n_feat = len(feat_cols)\n"
"    f1 = np.zeros((n, n_feat), dtype=np.float32)\n"
"    f2 = np.zeros((n, n_feat), dtype=np.float32)\n"
"    has_both = np.ones(n, dtype=bool)\n"
"    for i in range(n):\n"
"        k1, k2 = (seasons[i], team1s[i]), (seasons[i], team2s[i])\n"
"        if k1 in feat_dict: f1[i] = feat_dict[k1]\n"
"        if k2 in feat_dict: f2[i] = feat_dict[k2]\n"
"        if k1 not in feat_dict and k2 not in feat_dict: has_both[i] = False\n"
"    diffs = f1[:, diff_indices] - f2[:, diff_indices]\n"
"    X_pred = np.concatenate([f1, f2, diffs], axis=1)\n"
"    preds = np.full(n, 0.5)\n"
"    if has_both.sum() > 0:\n"
"        X_valid = X_pred[has_both]\n"
"        preds[has_both] = np.mean([m.predict_proba(X_valid)[:,1] for m in models], axis=0)\n"
"    return preds\n"
"\n"
"t0 = time.time()\n"
"pred1 = predict_vectorized(df_SubmissionStage1, feat_dict, models, feat_cols, diff_indices)\n"
"df_SubmissionStage1['Pred'] = pred1\n"
"df_SubmissionStage1[['ID','Pred']].to_csv(out_path+'Submission_M_Stage1.csv', index=False)\n"
"print(f'Stage1 完成: {len(pred1)} 条 [{pred1.min():.4f}, {pred1.max():.4f}] ({time.time()-t0:.1f}s)')\n"
"\n"
"t0 = time.time()\n"
"pred2 = predict_vectorized(df_SubmissionStage2, feat_dict, models, feat_cols, diff_indices)\n"
"df_SubmissionStage2['Pred'] = pred2\n"
"df_SubmissionStage2[['ID','Pred']].to_csv(out_path+'Submission_M_Stage2.csv', index=False)\n"
"print(f'Stage2 完成: {len(pred2)} 条 [{pred2.min():.4f}, {pred2.max():.4f}] ({time.time()-t0:.1f}s)')"
))

save_notebook(men_cells, os.path.join(
    r"C:\Users\86155\Desktop\kaggle\march-machine-learning-mania-2026\code",
    "男子比赛_完整预测.ipynb"))


# ====================================================================
# 女子比赛 notebook
# ====================================================================
women_cells = []

women_cells.append(make_md("# NCAA 女子篮球疯狂三月 - 完整预测流程\n"
    "数据范围：1998-2025赛季 | 详细统计从2010年起\n"
    "特殊处理：无Massey排名、无教练数据，需从零构建基础汇总表"))

women_cells.append(make_code(
"import pandas as pd\n"
"import numpy as np\n"
"import lightgbm as lgb\n"
"from sklearn.model_selection import StratifiedKFold\n"
"from sklearn.metrics import roc_auc_score\n"
"import warnings\n"
"warnings.filterwarnings('ignore')\n"
"\n"
"base = 'C:\\\\Users\\\\86155\\\\Desktop\\\\kaggle\\\\march-machine-learning-mania-2026'\n"
"data_path = base + '\\\\data\\\\'\n"
"out_path = base + '\\\\output\\\\'\n"
"print('环境准备完成')"
))

women_cells.append(make_md("## 1. 加载女子数据"))

women_cells.append(make_code(
"df_WTeams = pd.read_csv(data_path+'WTeams.csv')\n"
"df_WNCAATourneySeeds = pd.read_csv(data_path+'WNCAATourneySeeds.csv')\n"
"df_WRegularSeasonCompactResults = pd.read_csv(data_path+'WRegularSeasonCompactResults.csv')\n"
"df_WNCAATourneyCompactResults = pd.read_csv(data_path+'WNCAATourneyCompactResults.csv')\n"
"df_WRegularSeasonDetailedResults = pd.read_csv(data_path+'WRegularSeasonDetailedResults.csv')\n"
"df_WTeamConferences = pd.read_csv(data_path+'WTeamConferences.csv')\n"
"df_Conferences = pd.read_csv(data_path+'Conferences.csv')\n"
"\n"
"print(f'球队: {len(df_WTeams)}')\n"
"print(f'常规赛紧凑: {len(df_WRegularSeasonCompactResults)} 行')\n"
"print(f'常规赛详细: {len(df_WRegularSeasonDetailedResults)} 行')\n"
"print(f'锦标赛: {len(df_WNCAATourneyCompactResults)} 行')\n"
"print(f'种子: {len(df_WNCAATourneySeeds)} 行')"
))

women_cells.append(make_md("## 2. 从紧凑数据构建基础赛季汇总表\n"
    "男子有现成的 summary9，女子需要从零构建\n"
    "统计每支球队每个赛季的：总场次、胜场、胜率、场均得分、场均失分、净胜分"))

women_cells.append(make_code(
"df_compact = df_WRegularSeasonCompactResults.copy()\n"
"\n"
"# 拆成每队每场一行\n"
"win = df_compact[['Season','WTeamID','WScore','LScore']].copy()\n"
"win.columns = ['Season','TeamID','Points','OppPoints']\n"
"win['Win'] = 1\n"
"\n"
"lose = df_compact[['Season','LTeamID','LScore','WScore']].copy()\n"
"lose.columns = ['Season','TeamID','Points','OppPoints']\n"
"lose['Win'] = 0\n"
"\n"
"all_games = pd.concat([win, lose], ignore_index=True)\n"
"\n"
"w_summary = all_games.groupby(['Season','TeamID']).agg(\n"
"    total_games=('Win','count'),\n"
"    total_wins=('Win','sum'),\n"
"    total_points=('Points','sum'),\n"
"    total_opp_points=('OppPoints','sum')\n"
").reset_index()\n"
"\n"
"w_summary['win_rate'] = w_summary['total_wins'] / w_summary['total_games']\n"
"w_summary['avg_points'] = w_summary['total_points'] / w_summary['total_games']\n"
"w_summary['avg_opp_points'] = w_summary['total_opp_points'] / w_summary['total_games']\n"
"w_summary['avg_point_diff'] = w_summary['avg_points'] - w_summary['avg_opp_points']\n"
"\n"
"print(f'基础汇总: {len(w_summary)} 行, 赛季 {w_summary[\"Season\"].min()}-{w_summary[\"Season\"].max()}')\n"
"print(w_summary.head())"
))

women_cells.append(make_md("## 3. 添加种子信息"))

women_cells.append(make_code(
"df_seeds = df_WNCAATourneySeeds.copy()\n"
"df_seeds['Seed'] = df_seeds['Seed'].str[1:].str.rstrip('ab').astype(int)  # W01 → 1, W16a → 16\n"
"w_summary = w_summary.merge(df_seeds[['Season','TeamID','Seed']], on=['Season','TeamID'], how='left')\n"
"w_summary['Seed'] = w_summary['Seed'].fillna(17)  # 未进NCAA填17\n"
"print(f'种子合并完成, 有种子的球队: {(w_summary[\"Seed\"]!=17).sum()}')"
))

women_cells.append(make_md("## 4. 添加联盟强度\n"
    "联盟强度 = 该联盟所有球队本赛季的平均净胜分"))

women_cells.append(make_code(
"df_conf = df_WTeamConferences.copy()\n"
"w_summary = w_summary.merge(df_conf[['Season','TeamID','ConfAbbrev']], on=['Season','TeamID'], how='left')\n"
"\n"
"conf_strength = w_summary.groupby(['Season','ConfAbbrev'])['avg_point_diff'].mean().reset_index()\n"
"conf_strength.columns = ['Season','ConfAbbrev','conference_strength']\n"
"w_summary = w_summary.merge(conf_strength, on=['Season','ConfAbbrev'], how='left')\n"
"\n"
"# 无联盟的填充为全场最小值 - 2\n"
"min_val = w_summary['conference_strength'].min()\n"
"w_summary['conference_strength'] = w_summary['conference_strength'].fillna(min_val - 2)\n"
"print(f'联盟强度合并完成, 无联盟球队: {w_summary[\"ConfAbbrev\"].isnull().sum()}')"
))

women_cells.append(make_md("## 5. 添加NCAA锦标赛历史特征\n"
    "用当前赛季之前的NCAA锦标赛数据，避免数据泄露\n"
    "- played_ncaa: 历史上打入NCAA的次数\n"
    "- recent_3year_ncaa_win_rate: 近3年NCAA胜率"))

women_cells.append(make_code(
"df_tourney = df_WNCAATourneyCompactResults.copy()\n"
"\n"
"ncaa_features = []\n"
"for season in sorted(w_summary['Season'].unique()):\n"
"    past = df_tourney[df_tourney['Season'] < season]\n"
"    if past.empty:\n"
"        continue\n"
"\n"    # 历史NCAA参赛次数和胜率\n"
"    all_teams_in_ncaa = set(past['WTeamID']) | set(past['LTeamID'])\n"
"    \n"
"    for tid in all_teams_in_ncaa:\n"
"        wins = len(past[past['WTeamID'] == tid])\n"
"        losses = len(past[past['LTeamID'] == tid])\n"
"        total = wins + losses\n"
"        \n"
"        # 近3年\n"
"        recent = past[past['Season'] >= season - 3]\n"
"        r_wins = len(recent[recent['WTeamID'] == tid])\n"
"        r_total = len(recent[recent['WTeamID'] == tid]) + len(recent[recent['LTeamID'] == tid])\n"
"        \n"
"        ncaa_features.append({\n"
"            'Season': season, 'TeamID': tid,\n"
"            'played_ncaa': total,\n"
"            'recent_3year_ncaa_win_rate': r_wins / r_total if r_total > 0 else 0\n"
"        })\n"
"\n"
"df_ncaa_feat = pd.DataFrame(ncaa_features)\n"
"w_summary = w_summary.merge(df_ncaa_feat, on=['Season','TeamID'], how='left')\n"
"w_summary['played_ncaa'] = w_summary['played_ncaa'].fillna(0)\n"
"w_summary['recent_3year_ncaa_win_rate'] = w_summary['recent_3year_ncaa_win_rate'].fillna(0)\n"
"print(f'NCAA历史特征添加完成')"
))

women_cells.append(make_md("## 6. 添加详细技术统计特征\n"
    "女子详细数据从2010年起，计算投篮/三分/罚球命中率、场均助攻、失误\n"
    "2010年之前的球队这些字段填0"))

women_cells.append(make_code(
"df_detail = df_WRegularSeasonDetailedResults.copy()\n"
"\n"
"win_d = df_detail[['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO']].copy()\n"
"win_d.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']\n"
"lose_d = df_detail[['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO']].copy()\n"
"lose_d.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']\n"
"\n"
"detail_all = pd.concat([win_d, lose_d], ignore_index=True)\n"
"detail_agg = detail_all.groupby(['Season','TeamID']).agg({\n"
"    'FGM':'sum','FGA':'sum','FGM3':'sum','FGA3':'sum',\n"
"    'FTM':'sum','FTA':'sum','Ast':'sum','TO':'sum'\n"
"}).reset_index()\n"
"\n"
"detail_agg = detail_agg.merge(w_summary[['Season','TeamID','total_games']], on=['Season','TeamID'], how='left')\n"
"detail_agg['fg_pct'] = detail_agg['FGM'] / detail_agg['FGA'].replace(0, np.nan)\n"
"detail_agg['fg3_pct'] = detail_agg['FGM3'] / detail_agg['FGA3'].replace(0, np.nan)\n"
"detail_agg['ft_pct'] = detail_agg['FTM'] / detail_agg['FTA'].replace(0, np.nan)\n"
"detail_agg['ast_per_game'] = detail_agg['Ast'] / detail_agg['total_games']\n"
"detail_agg['to_per_game'] = detail_agg['TO'] / detail_agg['total_games']\n"
"\n"
"w_detail_feat = detail_agg[['Season','TeamID','fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game']]\n"
"w_summary = w_summary.merge(w_detail_feat, on=['Season','TeamID'], how='left').fillna(0)\n"
"print(f'详细统计特征添加完成, 总列数: {len(w_summary.columns)}')"
))

women_cells.append(make_md("## 7. 添加最近10场状态特征"))

women_cells.append(make_code(
"win_cols = ['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO','WScore','LScore','DayNum']\n"
"lose_cols = ['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO','LScore','WScore','DayNum']\n"
"\n"
"df_w = df_detail[win_cols].copy()\n"
"df_w.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']\n"
"df_l = df_detail[lose_cols].copy()\n"
"df_l.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']\n"
"\n"
"games = pd.concat([df_w, df_l], ignore_index=True)\n"
"games = games.sort_values(['Season','TeamID','DayNum']).reset_index(drop=True)\n"
"last10 = games.groupby(['Season','TeamID']).tail(10).copy()\n"
"\n"
"l10_agg = last10.groupby(['Season','TeamID']).agg(\n"
"    last10_games=('Points','count'),\n"
"    last10_wins=('Points', lambda x: (x > 0).sum()),\n"
"    last10_points=('Points','sum'),\n"
"    last10_opp_points=('OppPoints','sum'),\n"
"    last10_fgm=('FGM','sum'), last10_fga=('FGA','sum'),\n"
"    last10_fgm3=('FGM3','sum'), last10_fga3=('FGA3','sum'),\n"
"    last10_ftm=('FTM','sum'), last10_fta=('FTA','sum'),\n"
"    last10_ast=('Ast','sum'), last10_to=('TO','sum'),\n"
").reset_index()\n"
"\n"
"g = l10_agg['last10_games']\n"
"l10_agg['last10_win_rate'] = l10_agg['last10_wins'] / g\n"
"l10_agg['last10_avg_points'] = l10_agg['last10_points'] / g\n"
"l10_agg['last10_avg_opp_points'] = l10_agg['last10_opp_points'] / g\n"
"l10_agg['last10_avg_point_diff'] = (l10_agg['last10_points'] - l10_agg['last10_opp_points']) / g\n"
"l10_agg['last10_fg_pct'] = l10_agg['last10_fgm'] / l10_agg['last10_fga'].replace(0, np.nan)\n"
"l10_agg['last10_fg3_pct'] = l10_agg['last10_fgm3'] / l10_agg['last10_fga3'].replace(0, np.nan)\n"
"l10_agg['last10_ft_pct'] = l10_agg['last10_ftm'] / l10_agg['last10_fta'].replace(0, np.nan)\n"
"l10_agg['last10_ast_per_game'] = l10_agg['last10_ast'] / g\n"
"l10_agg['last10_to_per_game'] = l10_agg['last10_to'] / g\n"
"\n"
"l10_feats = l10_agg[['Season','TeamID',\n"
"    'last10_win_rate','last10_avg_points','last10_avg_opp_points','last10_avg_point_diff',\n"
"    'last10_fg_pct','last10_fg3_pct','last10_ft_pct','last10_ast_per_game','last10_to_per_game'\n"
"]].fillna(0)\n"
"\n"
"w_summary = w_summary.merge(l10_feats, on=['Season','TeamID'], how='left').fillna(0)\n"
"print(f'最近10场特征添加完成, 总列数: {len(w_summary.columns)}')"
))

women_cells.append(make_md("## 8. 构建训练数据集"))

women_cells.append(make_code(
"feat_cols = [\n"
"    'win_rate','avg_points','avg_opp_points','avg_point_diff',\n"
"    'Seed','conference_strength',\n"
"    'played_ncaa','recent_3year_ncaa_win_rate',\n"
"    'fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game',\n"
"    'last10_win_rate','last10_avg_points','last10_avg_opp_points',\n"
"    'last10_avg_point_diff','last10_fg_pct','last10_fg3_pct',\n"
"    'last10_ft_pct','last10_ast_per_game','last10_to_per_game'\n"
"]\n"
"print(f'特征数: {len(feat_cols)}')\n"
"\n"
"feat_dict = {}\n"
"for _, row in w_summary.iterrows():\n"
"    key = (int(row['Season']), int(row['TeamID']))\n"
"    feat_dict[key] = row[feat_cols].values.astype(np.float32)\n"
"\n"
"# 差值特征索引\n"
"diff_indices = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]\n"
"diff_names = ['win_rate_diff','point_diff_diff','seed_diff','conf_str_diff',\n"
"              'ncaa_cnt_diff','ncaa_win_rate_diff','fg_pct_diff','fg3_pct_diff',\n"
"              'ft_pct_diff','ast_diff','to_diff']\n"
"\n"
"train_samples = []\n"
"for _, row in df_WNCAATourneyCompactResults.iterrows():\n"
"    season, wteam, lteam = int(row['Season']), int(row['WTeamID']), int(row['LTeamID'])\n"
"    key_w, key_l = (season, wteam), (season, lteam)\n"
"    if key_w not in feat_dict or key_l not in feat_dict:\n"
"        continue\n"
"    f_w, f_l = feat_dict[key_w], feat_dict[key_l]\n"
"    diffs_w = [f_w[i] - f_l[i] for i in diff_indices]\n"
"    train_samples.append(list(f_w) + list(f_l) + diffs_w + [1])\n"
"    train_samples.append(list(f_l) + list(f_w) + [-d for d in diffs_w] + [0])\n"
"\n"
"t1_cols = [f'Team1_{c}' for c in feat_cols]\n"
"t2_cols = [f'Team2_{c}' for c in feat_cols]\n"
"df_train = pd.DataFrame(train_samples, columns=t1_cols + t2_cols + diff_names + ['y'])\n"
"print(f'训练样本: {len(df_train)} 条, 特征: {len(df_train.columns)-1} 维')\n"
"print(f'正负样本: {(df_train[\"y\"]==1).sum()} / {(df_train[\"y\"]==0).sum()}')"
))

women_cells.append(make_md("## 9. LGBM 5折交叉验证训练"))

women_cells.append(make_code(
"X = df_train.drop('y', axis=1)\n"
"y = df_train['y']\n"
"\n"
"skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
"auc_scores, models = [], []\n"
"\n"
"for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):\n"
"    model = lgb.LGBMClassifier(\n"
"        n_estimators=500, learning_rate=0.03, max_depth=6, num_leaves=31,\n"
"        reg_alpha=0.5, reg_lambda=1.0, subsample=0.8, colsample_bytree=0.8,\n"
"        min_child_samples=20, random_state=42, verbosity=-1\n"
"    )\n"
"    model.fit(\n"
"        X.iloc[train_idx], y.iloc[train_idx],\n"
"        eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],\n"
"        eval_metric='auc',\n"
"        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)]\n"
"    )\n"
"    auc = roc_auc_score(y.iloc[val_idx], model.predict_proba(X.iloc[val_idx])[:,1])\n"
"    auc_scores.append(auc)\n"
"    models.append(model)\n"
"    print(f'  Fold {fold+1}: AUC = {auc:.4f} (best iter: {model.best_iteration_})')\n"
"\n"
"print(f'\\n平均 AUC: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}')\n"
"\n"
"importance = pd.DataFrame({'feature': X.columns, 'importance': models[-1].feature_importances_})\n"
"importance = importance.sort_values('importance', ascending=False)\n"
"print('\\nTop 15 特征重要性:')\n"
"print(importance.head(15).to_string(index=False))"
))

women_cells.append(make_md("## 10. 生成女子预测提交文件\n"
    "使用向量化操作，仅对女子ID（TeamID >= 3100）进行预测"))

women_cells.append(make_code(
"import time\n"
"\n"
"def predict_vectorized_w(sub_df, feat_dict, models, feat_cols, diff_indices):\n"
"    ids = sub_df['ID'].str.split('_', expand=True)\n"
"    seasons = ids[0].astype(int).values\n"
"    team1s = ids[1].astype(int).values\n"
"    team2s = ids[2].astype(int).values\n"
"    n = len(sub_df)\n"
"    n_feat = len(feat_cols)\n"
"    f1 = np.zeros((n, n_feat), dtype=np.float32)\n"
"    f2 = np.zeros((n, n_feat), dtype=np.float32)\n"
"    has_both = np.ones(n, dtype=bool)\n"
"    for i in range(n):\n"
"        k1, k2 = (seasons[i], team1s[i]), (seasons[i], team2s[i])\n"
"        if k1 in feat_dict: f1[i] = feat_dict[k1]\n"
"        if k2 in feat_dict: f2[i] = feat_dict[k2]\n"
"        if k1 not in feat_dict and k2 not in feat_dict: has_both[i] = False\n"
"    diffs = f1[:, diff_indices] - f2[:, diff_indices]\n"
"    X_pred = np.concatenate([f1, f2, diffs], axis=1)\n"
"    preds = np.full(n, 0.5)\n"
"    if has_both.sum() > 0:\n"
"        X_valid = X_pred[has_both]\n"
"        preds[has_both] = np.mean([m.predict_proba(X_valid)[:,1] for m in models], axis=0)\n"
"    return preds\n"
"\n"
"df_s1 = pd.read_csv(data_path+'SampleSubmissionStage1.csv')\n"
"df_s2 = pd.read_csv(data_path+'SampleSubmissionStage2.csv')\n"
"\n"
"w_mask_s1 = df_s1['ID'].apply(lambda x: int(x.split('_')[1]) >= 3100)\n"
"w_mask_s2 = df_s2['ID'].apply(lambda x: int(x.split('_')[1]) >= 3100)\n"
"\n"
"t0 = time.time()\n"
"w_pred1 = predict_vectorized_w(df_s1[w_mask_s1].copy(), feat_dict, models, feat_cols, diff_indices)\n"
"df_s1.loc[w_mask_s1, 'Pred'] = w_pred1\n"
"df_s1[['ID','Pred']].to_csv(out_path+'Submission_W_Stage1.csv', index=False)\n"
"print(f'女子 Stage1: {w_mask_s1.sum()} 条 [{w_pred1.min():.4f}, {w_pred1.max():.4f}] ({time.time()-t0:.1f}s)')\n"
"\n"
"t0 = time.time()\n"
"w_pred2 = predict_vectorized_w(df_s2[w_mask_s2].copy(), feat_dict, models, feat_cols, diff_indices)\n"
"df_s2.loc[w_mask_s2, 'Pred'] = w_pred2\n"
"df_s2[['ID','Pred']].to_csv(out_path+'Submission_W_Stage2.csv', index=False)\n"
"print(f'女子 Stage2: {w_mask_s2.sum()} 条 [{w_pred2.min():.4f}, {w_pred2.max():.4f}] ({time.time()-t0:.1f}s)')"
))

women_cells.append(make_md("## 11. 合并男子+女子 → 最终提交"))

women_cells.append(make_code(
"# 读取男子预测\n"
"df_m1 = pd.read_csv(out_path+'Submission_M_Stage1.csv')\n"
"df_m2 = pd.read_csv(out_path+'Submission_M_Stage2.csv')\n"
"\n"
"# 读取女子预测\n"
"df_w1 = pd.read_csv(out_path+'Submission_W_Stage1.csv')\n"
"df_w2 = pd.read_csv(out_path+'Submission_W_Stage2.csv')\n"
"\n"
"# 合并：男子和女子预测各有覆盖，用 combine_first 或 merge\n"
"final1 = df_m1[['ID','Pred']].merge(df_w1[['ID','Pred']], on='ID', how='outer', suffixes=('_m','_w'))\n"
"final1['Pred'] = final1['Pred_m'].combine_first(final1['Pred_w'])\n"
"final1 = final1[['ID','Pred']].fillna(0.5)\n"
"\n"
"final2 = df_m2[['ID','Pred']].merge(df_w2[['ID','Pred']], on='ID', how='outer', suffixes=('_m','_w'))\n"
"final2['Pred'] = final2['Pred_m'].combine_first(final2['Pred_w'])\n"
"final2 = final2[['ID','Pred']].fillna(0.5)\n"
"\n"
"final1.to_csv(out_path+'Final_Submission_Stage1.csv', index=False)\n"
"final2.to_csv(out_path+'Final_Submission_Stage2.csv', index=False)\n"
"\n"
"print(f'最终 Stage1: {len(final1)} 行')\n"
"print(f'最终 Stage2: {len(final2)} 行')\n"
"print('全部完成！')"
))

save_notebook(women_cells, os.path.join(
    r"C:\Users\86155\Desktop\kaggle\march-machine-learning-mania-2026\code",
    "女子比赛_完整预测.ipynb"))

print("\n两个 notebook 生成完毕！")
