# TopoScale-EEG 研究方案

解压后以 main.tex 为主文件，编码为 UTF-8。使用包含中文语言包、Fandol 字体和 TikZ 的 TeX Live。Overleaf 中选择 XeLaTeX，主文档选择 main.tex。本地在项目根目录连续运行两次 xelatex main.tex 以解析参考文献。也可运行 latexmk -xelatex main.tex。

main.tex 管理署名与排版。sidA 和 sidB 分别对应温云翔、齐奥的学号。sections/ 为五个正文源文件，figures/route.tex 为可编辑技术路线图，references.tex 维护参考文献与三个数据入口。研究方案中的样本量来自发布页或原始论文，实际入组人数、算力与实验结果将在研究执行时登记。
data/sources.csv 汇总各数据入口、分析子集和用途。
