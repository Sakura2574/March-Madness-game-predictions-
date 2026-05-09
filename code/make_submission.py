"""整理最终提交文件到桌面"""
import pandas as pd

df = pd.read_csv(r'C:/Users/86155/Desktop/kaggle/march-machine-learning-mania-2026/output/Final_Submission_Stage2.csv')
df['Pred'] = df['Pred'].round(6)
df[['ID', 'Pred']].to_csv(r'C:/Users/86155/Desktop/submit_2026.csv', index=False)
print(f'Saved to desktop: {len(df)} rows')
print(f'Sample:')
print(df.head(5).to_string(index=False))
print('...')
print(df.tail(3).to_string(index=False))
