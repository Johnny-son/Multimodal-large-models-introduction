# LLM 工具与 Agent 工程

![LLM 应用技术图谱](images/tool.png)

```text
Transformer 基础
  -> Prompt / Function Calling / RAG / Fine-tuning
  -> MCP 与工具集成
  -> 单 Agent：循环、上下文与 Skill
  -> 评估、可观测性与安全约束
  -> 部署、成本与运行效率
  -> 必要时再采用 Multi-Agent
```

## 1. 模型能力与应用增强

### LLM 基础

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)：Transformer 的原始论文；重点理解 self-attention、multi-head attention、位置编码和 decoder 的自回归生成。
- 当下主流文本 LLM 通常采用 decoder-only Transformer。理解这一点有助于解释上下文窗口、token 生成和工具调用的工作方式。

### Prompt Engineering

Prompt 是引导模型输出的输入，包括系统指令、用户请求、示例和上下文资料。提示词工程通过约束任务、输出格式与上下文来提高可控性，不会修改模型参数。

- [Prompt Engineering Notes](https://www.aneasystone.com/archives/2024/01/prompt-engineering-notes.html)

实践关注点：明确角色与任务、提供必要上下文、规定结构化输出、用少量示例消除歧义，并为失败输入设计边界条件。

### Fine-tuning

微调会使用任务数据继续训练模型参数，使其更适合稳定、重复的特定任务。它通常不是补充事实知识的首选方案；频繁变化的知识更适合 RAG。

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)：以低秩增量减少微调的可训练参数和显存成本。

### RAG

RAG（Retrieval-Augmented Generation）先检索外部知识，再将证据放入上下文供模型生成。它适用于私有知识、需要可追溯引用或知识经常更新的任务。

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)

一个可用的 RAG 不止是“向量库 + LLM”。最小链路通常为：文档解析 -> 分块 ->
索引 -> 检索与过滤 -> 重排序 -> 上下文组装 -> 带引用生成 -> 评估。

实践应重点比较：

- `chunking`：分块长度、重叠、标题和元数据是否保留；
- `retrieval`：向量检索、关键词检索和混合检索各自召回了什么；
- `reranking`：是否能把真正有用的证据排到模型上下文的前部；
- `证据一致性（grounding）`：回答是否能由检索证据支持，无法支持时能否明确拒答；
- `evaluation`：分别评估检索相关性、答案正确性、基于证据程度、延迟和成本。

- [Evaluation of Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2405.07437)

## 2. 工具与外部系统集成

### Function Calling

Function calling 指模型按预定义 schema 产出结构化调用意图；实际执行、权限校验、重试和结果返回仍由应用程序负责。它让模型能够参与调用外部系统，但不能把模型输出直接当作可信指令。

- [OpenAI Function Calling Guide](https://platform.openai.com/docs/guides/function-calling)

### Structured Outputs

Structured outputs 让模型按 JSON Schema 等约束返回稳定的数据结构。它适合信息抽取、表单填充、工具参数和工作流节点之间的交接；但“结构合法”不代表内容正确，业务规则仍须在程序中校验。

- [OpenAI Structured Outputs Guide](https://platform.openai.com/docs/guides/structured-outputs)

实践顺序：先定义数据 schema，再要求模型输出，随后做 schema、权限、范围和幂等性校验，最后才执行外部操作。

### MCP

MCP（Model Context Protocol）为模型客户端连接工具、资源和提示模板提供统一协议。它解决的是集成标准化与复用，不等同于 Agent 本身。

- [MCP Official Documentation](https://modelcontextprotocol.io/docs/getting-started/intro)
- [MCP Authorization Specification](https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization)

理解 MCP 时，应同时关注工具定义、身份认证和权限边界。远程 MCP server 往往能接触真实数据或执行操作，因此不能把“能连接”视为“可以无限信任”。

## 3. Agent 设计

### 单 Agent

最小 Agent 可以理解为：`LLM + 指令 + 工具 + 状态`。它通常通过「思考 / 决策 -> 行动 -> 观察结果 -> 下一步」的循环完成多步骤任务。

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Agent Workflow Design Patterns](https://medium.com/binome/ai-agent-workflow-design-patterns-an-overview-cf9e1f609696)

设计重点：任务是否可分解、何时停止、工具失败如何恢复、哪些操作必须由程序或人工确认。

### Context Engineering

上下文工程关注如何选择、压缩、隔离和更新模型可见的信息，包括系统指令、对话历史、检索内容、工具结果和长期记忆。上下文越多不一定越好，噪声、过期信息和冲突指令都会削弱结果。

- [Context Engineering for Agents](https://blog.langchain.com/context-engineering-for-agents/)
- [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

需要进一步区分三类状态：当前任务的工作记忆、跨会话的长期记忆，以及由程序持久化的事实状态。长任务中还要设计 token 预算和上下文压缩策略；安全约束、权限与用户确认不应因摘要或截断而丢失。

### Agent Skills

Skill 是可按需加载的能力包，常包含说明、脚本、模板和领域知识。它用于沉淀可复用 SOP；Skill 本身不是一个独立执行或协作的子 Agent。

- [Claude Agent Skills](https://claude.com/blog/equipping-agents-for-the-real-world-with-agent-skills)
- [Agent Skills Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- [Agent Skills](https://agentskills.io/home)

### Harness Engineering

Harness engineering 是为 Agent 构建可控执行环境的工程实践：明确输入输出契约、权限、状态持久化、可观测性、测试集、评估与反馈循环。它决定系统能否可靠完成长任务，而不只是单次回答是否聪明。

- [Harness Engineering](https://openai.com/zh-Hans-CN/index/harness-engineering/)

### Multi-Agent

多 Agent 适用于任务可以清楚分工、并行收益明显，或需要隔离不同上下文与权限的场景。不要为简单的顺序任务强行拆分：协调成本、token 消耗和调试难度都会上升。

- [Building Multi-Agent Systems: When and How to Use Them](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)

## 4. 可靠性、安全与可观测性

### 评估（Evals）与可观测性

LLM 系统不能只凭少量演示判断效果。应先定义真实任务集和成功标准，再保留完整执行轨迹（trace）：模型输入输出、工具调用、状态变化、耗时、token 与成本。每次修改 prompt、模型、工具或检索策略后，都运行同一组回归测试。

一个最小评估闭环为：`任务集 -> 多次执行 -> 执行轨迹 -> 评分器 -> 指标 -> 回归测试`。

- `任务集`：覆盖常见、边界和历史失败案例；
- `评分器（grader）`：优先采用代码或可验证结果；语义质量可结合模型评分与人工抽检；
- `指标`：任务成功率、工具成功率、拒答正确率、延迟、token 和成本；
- `执行轨迹（trace）`：用于定位失败发生在检索、规划、工具调用还是最终生成。

- [Demystifying Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)

### Agent 安全与权限

Prompt 不应被视为安全边界。用户输入、网页、文件、RAG 文档和工具返回内容都可能携带 prompt injection；连接工具后，风险还会扩展为越权、数据外泄和误操作。

最低限度的防护包括：

- 工具采用最小权限，读写和高风险操作分离；
- 对外部输入与模型输出做结构化校验，不将模型文本直接拼接为命令；
- 删除、付款、发信、发布等不可逆操作设置人工确认；
- 使用沙箱隔离代码执行，限制 token、重试次数、调用深度与预算；
- 隔离不同用户和会话的记忆，记录审计日志，并将攻击样本加入回归测试。

- [OWASP LLM Prompt Injection Prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- [OWASP AI Agent Security](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)
- [OWASP MCP Security](https://cheatsheetseries.owasp.org/cheatsheets/MCP_Security_Cheat_Sheet.html)

## 5. 推理部署与成本

当原型需要自托管或服务多个用户时，模型本身之外还要理解推理系统：KV cache、请求批处理、量化、流式输出、缓存、限流和模型路由。它们共同决定吞吐、首 token 延迟、总延迟和 GPU 成本。

- [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180)：用分页式 KV cache 管理减少显存浪费，是理解高吞吐 LLM serving 的一个好起点。

学习时无需先搭建完整集群，但应能回答：请求量增加时瓶颈在哪里？为什么长上下文更贵？何时用更小的模型、缓存或异步队列，而不是直接扩容？

## 6. 协议观察：A2A

MCP 处理的是 AI 应用如何连接工具、资源与上下文；A2A（Agent2Agent）关注独立 Agent 之间如何发现能力、交换信息和协作。对个人项目暂时不必优先实现，但当系统出现跨团队、跨框架或远程 Agent 协作需求时值得回看。

- [Agent2Agent Protocol Announcement](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/)

## 7. 实现与源码阅读

- [nanobot](https://github.com/HKUDS/nanobot)：适合从精简实现理解个人 Agent 的基本结构。
- [claw-code](https://github.com/instructkr/claw-code)：Claude Code 风格的开源实现，可用于观察工具循环与 CLI 交互组织。
- [claude-code-fork](https://github.com/hesreallyhim/claude-code-fork)：另一个可阅读的 Claude Code 风格实现。
- [Claude Code Source Walkthrough](https://www.youtube.com/watch?v=DXTS82fJO9A)
