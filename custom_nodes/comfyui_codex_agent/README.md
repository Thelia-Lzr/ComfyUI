# Comfy Agent 的模型来源

使用本机地址打开 ComfyUI。原版 **Comfy Agent** 输入区下方的「@」右边有一个模型来源图标。

- **本机 Codex** 默认启用，使用已有的 Codex 登录。右侧显示当前模型与思考强度，点击后可以选模型、拖动滑条或恢复该模型的默认档位。
- **Comfy 官方** 使用官方模型、权限设置和账号。通过终端启动时传入 `--enable-agent` 可启动官方后端。
- **Responses API** 可在「设置 → Responses API」新增多个来源。填写来源名称、API 基础地址和密钥后，点击「获取模型列表」，搜索并勾选要添加的模型，也可以手动填写模型 ID。原生 OpenAI 的基础地址是 `https://api.openai.com/v1`。模型有可调思考强度时，按顺序填写该模型支持的档位和默认值，选中该来源后会在模型菜单下方显示滑条。
- 发给本机 Codex 的消息会自动附上当前画布。回复和工具活动会在对话中逐步显示。Codex 可以查询节点并生成工作流修改。
- 点击「应用到当前工作流」即可应用修改，支持撤销。发出请求后如果画布已变化，可点击「打开工作流草稿」在新标签页查看。

桌面安装会使用相邻 `ComfyUI_frontend/dist` 中的本地构建。首次使用或重建后需要重启 ComfyUI。开发时在前端仓库运行 `pnpm install --frozen-lockfile` 和 `pnpm run build:dist`。启动参数 `--front-end-root` 可以显式指定需要使用的前端。

本机模型、思考档位及流式事件由 Codex App Server 提供。模型和档位选择保存在当前浏览器。已完成的对话和工具记录保存在 ComfyUI 用户目录，点击原版聊天记录可以重开、改名或删除。最近 12 条消息供追问使用。`COMFY_CODEX_BINARY` 可指定 CLI 路径，`COMFY_CODEX_MODEL` 可设置模型默认值。

选择 Responses API 来源后，Agent 会将聊天上下文和当前画布发送至该来源配置的服务。密钥保存在 ComfyUI 用户目录下的专用文件中，设置接口只返回密钥是否已保存。
