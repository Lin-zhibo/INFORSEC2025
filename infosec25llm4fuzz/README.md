# infosec25llm4fuzz

## ⚠️ 许可声明（License Notice）

本项目源代码以**限制性开源**方式发布，**仅供学习、研究和个人使用**。  
**禁止**任何形式的**转载、复制、再发布、商业化使用**或**衍生闭源分发**，除非获得作者书面授权。

如需使用、转载或集成本项目代码，请联系：[zxhree@163.com]

完整许可条款请参见 [LICENSE](LICENSE) 文件。

## 介绍
Infosec 2025夏令营，大语言模型结合模糊测试部分课堂脚本。

## 环境准备

### ubuntu环境

ubuntu 22.04以上(wsl2也可以).

python 3环境

### 安装llvm

```bash
apt install llvm clang python3-pip python3
```

### python环境

```bash
pip install numpy openai pillow pillow-jxl-plugin
pip install notebook jupyter
```
### j40工程

本项目已经包含，在j40目录中。

### 大语言模型

按照尹斌老师课堂上的要求准备，最好使用qwen3 32b及以上的模型，更小的模型可能会生成出问题。
课堂演示使用的是qwen3 32b模型。
模型调用接口的openai形式在代码中已经提供，同学们根据自己的key和网址进行更改。

## 课前准备

### libfuzzer编译

```bash
cd j40
clang -fsanitize=fuzzer,address -fprofile-instr-generate  -fcoverage-mapping j40-fuzz.c -o test
```

此时在j40目录下，生成名为test的libfuzzer二进制。

### libfuzzer运行

```bash
cd j40
./test ./corpus -runs=2 -detect_leaks=0
```

### 查看覆盖率

```bash
llvm-profdata merge -sparse *.profraw -o default.profdata
llvm-cov report test -instr-profile=default.profdata
```


