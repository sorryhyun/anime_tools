import type { Dict } from "./en";

const zh: Dict = {
  langName: "中文",
  common: {
    cancel: "取消",
    save: "保存",
    close: "关闭",
    browse: "浏览（相对于主目录）",
    on: "开",
    off: "关",
    running: "运行中",
    downloading: "下载中",
    installed: "已安装",
    missing: "缺失",
    present: "已设置",
    dragToResize: "拖动调整大小",
    revealFile: "在文件管理器中显示此文件",
    revealDir: "在文件管理器中打开此文件夹",
    revealFailed: "主机上没有可打开的文件管理器",
  },
  header: {
    images: (n, root) => `${root} 中有 ${n} 张图片`,
    noToken: "⚠ 没有 HF 令牌",
    noTokenHint: "打标模型主干和 SAM3 在 Hub 上需要授权 — 请在设置中填入令牌",
    showSidebar: "展开数据集侧栏",
  },
  menu: {
    open: "设置与状态",
    settings: "⚙ 设置…",
    advanced: "高级",
    models: "模型与权重",
    update: "更新",
    updateReady: "有新版",
    hfToken: "HF 令牌",
    notSet: "⚠ 未设置",
    guidebook: "📖 指南书",
    showHelp: "显示全部说明",
    language: "语言",
  },
  help: {
    hide: "隐藏说明",
    show: "显示说明",
    showWarn: "显示说明（此阶段有警告）",
  },
  tree: {
    modeTree: "目录",
    modeTreeHint: "数据集所在的目录结构",
    modeGroups: "分组",
    modeGroupsHint: "Groups 阶段找出的近似图片分组",
    modeTemp: "临时",
    modeTempHint:
      "拖放到窗口上的图片 — 存放在 workspace/_temp，阶段也在其中运行，Export 不会导出它们。按 Delete 键删除当前打开的图片",
    tempEmpty: "把图片或文件夹拖放到窗口上即可在这里打开。",
    tempClear: "删除临时区的全部内容",
    tempClearArmed: "再点一次即删除拖入的图片及由其运行出的所有结果",
    tempClearConfirm: "删除？",
    uploading: (done, total) => `正在上传 ${done}/${total}…`,
    rescan: "重新扫描数据集",
    collapse: "收起侧栏",
    filter: "过滤…",
    scanning: "扫描中…",
    reading: "读取中…",
    noImages: "没有匹配的图片。",
    noRoot: "整理主目录下没有 {0}。请在 ⚙ 设置中把根目录指向你的数据集。",
    truncated: (shown, total) => `共 ${total} 张，显示 ${shown} 张 — 用过滤缩小范围`,
    more: (n) => `+ 还有 ${n} 项`,
    capMaster: "master — 手写的标注；编辑会保存到 workspace/master",
    capRevised: "revised — workspace/resized，阶段输出",
    capVariants: "variants — .variants.txt，自动生成且只读",
    onDisk: "已在磁盘上",
    capMissing: "缺失",
    flagPending: "上一次运行改动了这张图片",
    flagResized: "resized — workspace/resized 中有这张图",
    flagMask: "有掩膜",
    flagOcr: "有文字 — OCR 阶段在这张图片中检测到文本框",
    flagExcluded:
      "已排除 — 文件已移到 workspace/_excluded，resize 会跳过它，导出会发布到 _excluded/ 下",
    root: "（根目录）",
    group: (id) => `分组 ${id}`,
    groupHint: (id, cos) => `分组 ${id} — 两两 CLS 余弦均值 ${cos}`,
    ungrouped: "未分组",
    noManifest: "还没有 {0} — 先在停靠栏运行 {1}，然后回到这里。",
    buildGroups: "Groups › Build groups",
    staleLabel: "较旧的清单",
    staleHint: "— 重新生成以采用当前的分组判定。",
    clustersNothing: "{0} 在这个列表里没有聚出任何分组",
    builtFrom: " — 它是基于 {0} 生成的",
  },
  item: {
    loading: "加载中…",
    pick: "请在左侧选择一张图片。",
    keys: "↑/↓ 或 j/k 切换图片 · shift/⌘/Ctrl+点击可比较多张 · ⌘/Ctrl+Enter 保存标注",
    views: {
      image: "原图",
      overlay: "掩膜",
      ocr: "文本框",
    },
    overlayHint: "在图片上用粉色标出训练时排除的区域",
    overlayNeeds: "需要同时有图片和掩膜",
    notGenerated: "尚未生成",
    noOverlay: "这张图没有可叠加的内容",
    noView: (view) => `这张图没有${view}`,
    readOnly: "只读",
    /** {0} 是下限值，例如 "0.50 MP"。显示在像素数标签上。 */
    zoomHint: "⌘/Ctrl+滚轮放大 · 拖动平移 · 双击恢复",
    exclude: "排除",
    excludeHint:
      "把这张图片移出流水线：缩放副本、掩膜和 OCR 边车文件都会移到 workspace/_excluded，此后 resize 会跳过它，导出也会发布到 <out>/_excluded 而不是训练器读取的那棵树。源图片和 master 描述不会被动。",
    restore: "放回去",
    restoreHint: "把所有文件移回原来的树，并把这张图片从台账中删除，各阶段就又能看到它了。",
    excluded: "已排除",
    /** {0} 是排除时间，已格式化。 */
    excludedAt: (when: string) => `于 ${when} 移出流水线`,
    /** {0} 是移进 workspace/_excluded 的文件数。 */
    excludedFiles: (n: number) => `workspace/_excluded 中有 ${n} 个文件`,
    /** 因原位置已被占用而留下的文件。 */
    excludeKept: (n: number) => `有 ${n} 个文件留在 _excluded — 原路径已被占用`,
  },
  compare: {
    title: (n) => `${n} 张图片`,
    hint: "shift+点击扩大范围 · ⌘/Ctrl+点击逐张加入或移除 · Esc 关闭",
    open: "单独打开这张图片",
    noCaption: "尚无标注",
    more: (n) => `另有 ${n} 张未显示 — 缩小选择范围即可查看`,
    modes: { grid: "网格", slider: "滑块", diff: "差异" },
    modeHint: "两张图片的比较方式：并排、用分割线叠加切换，或像素差异",
    swap: "交换左右",
    sliderHint: "拖动分割线在两张之间切换 · Ctrl/⌘+滚轮缩放，拖动平移",
    diffHint: "黑色表示相同，越亮差异越大 · Ctrl/⌘+滚轮缩放",
    gainHint: "放大差异 — 255 级中仅差几级的像素在 ×1 下是黑色",
    diffStats: (mean, changed, threshold, size) =>
      `平均 |Δ| ${mean}% · ${changed}% 的像素差异超过 ${threshold}/255 · 按 ${size} 计算`,
    alignCrop: (a, b, left) =>
      `尺寸不同（${a} / ${b}）— 已将${left ? "左侧" : "右侧"}图片按另一张的比例居中裁剪（与分桶缩放的裁剪方式相同）`,
    alignStretch: (a, b) =>
      `尺寸不同（${a} / ${b}）— 拉伸比裁剪对得更齐，因此右侧图片已拉伸到左侧图片的画框`,
  },
  drop: {
    title: "松开即在临时中打开",
    hint: "将复制到 workspace/_temp — 不会改动数据集",
  },
  ocr: {
    title: "图像中的文字",
    /** {0} is how many lines were recognized. */
    count: (n: number) => `${n} 行`,
    readOnly: "由 OCR 阶段生成",
    /** The seq badge, the header count and the preview tab: the boxes the
        detector drew, over the resized copy they were read from. */
    boxesHint: "在该阶段读取的图像上画出每一行的框",
    boxesNeeds: "需要读取这段文字时用的缩放副本",
    /** {0} is the line's seq number. The hint on one line's badge. */
    showBox: (seq: number) => `在图像上显示第 ${seq} 行 — 再次点击显示全部`,
    /** Under the picture while every box is drawn. {0} is how many. */
    boxesAll: (n: number) => `该阶段读取的图像上共 ${n} 个文本框`,
    /** Under the picture while one line is drawn alone. {0} is its seq. */
    boxesOne: (seq: number) => `仅显示第 ${seq} 行 — 再次点击徽章显示全部`,
    weak: "不进入描述",
    weakHint:
      "低于检测置信度或字形大小下限：边车文件仍会保留该行，但 Export 的 --combine_ocr 不会写进描述。",
    /** The row's hint: {0} is the detector's confidence in the box, {1} the reader's in the text
        (either 0 when nothing stood behind it). */
    scores: (det: number, read: number) =>
      `框 ${det.toFixed(2)} · 识别 ${read.toFixed(2)} · 在图像中的左上角坐标（像素）`,
  },
  caption: {
    master: "master",
    history: "history",
    revised: "revised",
    variants: "variants",
    where_master: "手写；各阶段只读取它",
    where_history: "这条标注以前的内容 — 覆盖它的那次运行之前的样子",
    where_revised: "阶段输出；下一次运行会改写它，而当前这段文本会留作一个版本",
    where_variants: "自动生成 — v0 是未改动的 revised 标注，在这里手改会被覆盖",
    diffHere: "上次运行改写了这个版本",
    diffElsewhere: (kind: string) => `上次运行改写的是 ${kind} — 打开`,
    new: "新建",
    revert: "还原",
    save: "保存",
    saveHint: "⌘/Ctrl+Enter",
    empty: "还没有标注文件 — 输入后保存",
    saved: "已保存 — 之前的文本已留在上方的版本里；接着运行训练器的 TE 重新编码",
    savedStale: "已保存 — .variants.txt 已过期；请重新运行 correct 和训练器的 TE 重新编码",
    noCaption: "没有标注",
    noHistory: "没有记录到改动 — 这条标注只被写过一次",
    tags: (n) => `${n} 个标签`,
    clauses: (n) => `${n} 个从句`,
    unsaved: "未保存的预览",
    lookUpHint: "双击标签可查询词条",
    bag: "标签集合",
    groups: "分组",
    groupsHint: "按“标签分组”阶段删除它时所属的分组，给每个标签着色",
    groupNone: "无分组",
    groupNoneHint: "Danbooru KB 不认识这些标签，任何分组都不会删掉它们",
    groupSolo: "只显示这个分组 — 再点一次显示全部",
    groupsNoKb: "标签分组需要 Danbooru 标签库 — 在 设置 › 模型 中获取",
  },
  analysis: {
    badge: "分析",
    badgeHint:
      "人物位置标注阶段最近一次在这张图里看到的东西：它切出的实例掩码，以及对每个实例的判断",
    position: "人物位置标注",
    audit: "多视角审查",
    proposed: "已提议",
    detected: (n, expected) =>
      expected == null ? `检出 ${n} 个` : `检出 ${n} 个 / 标注里 ${expected} 个`,
    noTags: "无标签",
    moved: "从标签堆里移走的：",
    witnesses: "依据：",
    suggested: "建议标签：",
    auditFacts: (mv, people, agree) =>
      `multiple views ${mv} · 人数 ${people} · 同一人物一致度 ${agree}`,
    where: "按图片保存在位置报告旁边；再对这张图运行一次就会被替换",
  },
  diff: {
    written: "已写入",
    changed: "改动内容",
    from: (before, after) => `${before} → ${after}`,
    by: (stage) => `来自 ${stage}`,
    lastRun: "上一次运行",
    onDisk: "磁盘上就是它",
    stale: "已被取代",
    staleHint: "这次运行之后标注又变过 — 当前内容在上方的编辑器里",
    reordered: "标签相同，只是顺序变了 — 见下方文本。",
  },
  tag: {
    what: (tag) => `"${tag}" 是什么？`,
    posts: (n) => `${n} 个作品`,
    close: "关闭 (Esc)",
    looking: "查询中…",
    notInstalled: "还没有下载 Danbooru 标签库。标注纠正用它来核对标签，这个面板读的也是它。",
    getIt: "在 设置 › 模型 中获取",
    unknown: "不是 Danbooru 标签 — 可能是 Anima 质量标签、位置短语，或拼写错误。",
    noDescription: "这个标签没有 wiki 说明。",
    matchedAs: (name) => `按“${name}”匹配到。`,
  },
  picker: {
    title: "选择路径",
    use: "使用此文件夹",
  },
  settings: {
    paneTitle: { general: "设置", advanced: "高级设置", models: "模型与权重", update: "更新" },
    home: "主目录",
    modelsDir: "模型目录",
    roots: "数据集根目录",
    rootsHelp:
      "相对于整理主目录；各棵树按同一相对路径对应。工具只写工作区 — {0} 只归 Export 使用。",
    rootHelp: {
      src: "输入 — 源图片和手写的 master 标注；从不写入",
      master: "工作区 — 修订过的 master 标注",
      dst: "工作区 — 缩放图、derived 标注和 .variants.txt",
      masks: "工作区 — {stem}_mask.png，与源子目录结构一致",
      out: "输出 — Export 发布的位置；训练器读取的那棵树",
    },
    rootMissing: "不存在 — ",
    stageDefaults: "阶段默认值",
    stageDefaultsHelp:
      "会填进每个需要它们的阶段，因此各阶段表单不再重复询问。留空则使用 CLI 自己的默认值。{0} 特意不在这里：每个阶段会自动判断。{1} 是唯一没有自己命令行标志的一项：每个阶段在它下面各有自己的目录（{2}、{3}），所以移动根目录会一起移动，且不会让两个阶段指向同一份报告 — 整理审核的应用也从这里回读审核报告。",
    reportRootHint: "各阶段 report.json 的落点 — 留空则放在 dst 根目录旁",
    maskRootHint: "各生成器自有掩码目录的落点 — 留空则放在合并所填充的 masks 根目录旁",
    preprocessHelp:
      "它处理的图片和阶段完全相同，因此对单张图片 Apply 只会缩放那一张。已经是最新的图片会跳过，所以重跑几乎不花代价。档位必须与训练器的 {0} 一致。",
    hf: "Hugging Face",
    token: "令牌",
    tokenPlaceholder: "hf_…（由 huggingface_hub 保存，不会再次显示）",
    tokenHelp: "打标模型主干和 SAM3 权重在 Hub 上需要授权 — 首次运行需要一个有读取权限的令牌。",
    models: "模型",
    modelsHelp:
      "每个阶段首次使用时会自行下载所需内容 — 这些按钮只是把等待，以及授权仓库可能的拒绝，挪到你挑好的时刻。下载也是一个任务：一次一个，并且报告在这里而不是阶段栏，所以这个对话框可以一直开着。",
    downloadAll: (n) => `下载全部 ${n} 个缺失模型`,
    allInstalled: "所有模型都已安装",
    download: "下载",
    redownload: "重新下载",
    downloadingRow: "下载中…",
    downloadPack: "下载整包",
    redownloadPack: "重新下载整包",
    gated: "需要授权 — 请用与上面令牌相同的账号{0}。",
    gatedLink: "接受条款",
  },
  stage: {
    panels: {
      Resize: "缩放",
      Autotag: "自动标签",
      Curate: "标注整理",
      OCR: "OCR 标注",
      Groups: "分组",
      Masks: "掩码",
      Export: "导出",
    },
    titles: {
      resize: "缩放到桶尺寸",
      autotag: "自动生成标签",
      position: "人物位置标注",
      correct: "标签校正",
      drop_groups: "删除标签分组",
      audit: "多视角审查",
      ocr: "识别图中文字",
      groups: "相似图片分组",
      masks_sam: "SAM3 掩码",
      masks_merge: "合并掩码",
      export: "导出工作区",
    },
    shorts: {
      position: "人物位置标注",
      correct: "标签校正",
      drop_groups: "标签分组",
      audit: "审查",
      masks_sam: "设置",
      masks_merge: "合并",
    },
    docs: {
      resize:
        "把标注 master 缩放进每个阶段都会读的桶分辨率树。\n\n" +
        "其他阶段一律走 --dst，所以只存在于 --src 里的图片对它们是看不见的。每张图落进缩得最少的那一档 --target_res，并在该档的 token 带宽内保持原有比例；几何与训练器的 make preprocess-resize 一致，所以谁先跑，另一边就跳过。\n\n" +
        "总是写入；没有试运行，已经在目标桶里的图片不会重新解码，直接跳过。glob 按 --src 匹配。",
      autotag:
        "用 Anima Tagger 给数据集打标签，并写入 revised 标注。\n\n" +
        "遍历缩放树，为每张图提出一份标注，--mode 有三种：missing（没有任何标注说到的图片，默认）、merge（保留从句，只补上新标签）、overwrite（整份替换）。读的是 revised，没有就退回 master；写的永远是 revised，被顶掉的文本作为 {stem}.history.txt 的一个版本留下。\n\n" +
        "默认试运行，--apply 才写。TE 缓存会过期却看着像新的，所以真正应用之后请接着跑 make preprocess-te。",
      position:
        "把多主体的标注改写成位置从句（SAM3 + Anima Tagger）。\n\n" +
        "在缩放后的数据集上按 检测 → 排序 → 裁剪并抹除 → 打标签 → 组合 推进，把每个可归属的标签从扁平的标签袋移进它自己的从句（--flatten 是反向的一遍）。从句只落在 --dst 下的 revised 标注上，绝不落在标注 master 上。见 docs/position_captions.md。\n\n" +
        "默认试运行，--apply 才写，并且会丢掉过期的 .variants.txt 附文件，所以之后请重新跑一次 TE 编码。",
      correct:
        "在缩放后的预处理图片旁边写下校正过的标注。\n\n" +
        "就地校正 revised 标注，只有当一张图还没有 revised 时才去读 master，变体附文件是可选的。总是写入：没有试运行，也没有报告。",
      drop_groups:
        "从 revised 标注中整组删除标签（画师、服装、光照等）。\n\n" +
        "只做删除：剩下的标签保持原位，也不添加任何东西 — 没有分桶排序、没有触发词、没有 @no-artist，那些是 Correct 围绕同一次删除所做的事。用于画风或概念 LoRA：让触发词去学被删掉的标签原本会解释的东西。Danbooru KB 不认识的标签永远不会被删。读的是 revised 标注，只有没有 revised 的图片才读 master，从不改动 master。\n\n" +
        "默认试运行，--apply 才写，之后请重新跑一次 TE 编码。",
      audit:
        "审查 1girl 的标注，找出其实是同一个人多个视角的图片。\n\n" +
        "扫过位置阶段以 single-subject 跳过的图片，把 girl 提示词找到两个以上主体的全部报告出来。见 docs/multiview_audit.md。位置阶段用 --multiview_audit 把这一步当作自己的第一个阶段来跑，平常都是从那儿进来的。\n\n" +
        "默认试运行；--apply 会把缺的标签写进 --dst 下的 revised 标注，不写 master，之后请重新跑一次 TE 编码。",
      ocr:
        "读出每张图里的文字，并记下它写了什么。\n\n" +
        "遍历缩放树，用 AnimeText 检测器（anime_tools.ocr.animetext，torch 上的 YOLO12；首次使用下载 54 MB，权重是 GPL-3.0，从不随包分发）框出每一块文字，再用漫画 VL 阅读器（anime_tools.ocr.reader，在手写拟声词上微调过的 PaddleOCR-VL-1.6；torch，首次使用约 2.8 GB）读出每个框，把 {stem}.ocr.txt 写进 OCR 树，布局与缩放树一致。不读也不写任何标注，之后也不需要重新编码 TE。\n\n" +
        "对白框里的台词和画在画面上的拟声词由同一个检测器一起框。一个框的读取就是一行，所以被解码守卫挡下的读取会连框一起丢掉。给了 --mask_dir，文字掩码里没有被任何框覆盖的连通块也会当作独立的行读出来（det 0.000）。每一行都带着检测器的框置信度（det）和阅读器的平均 token 置信度（score）。\n\n" +
        "默认试运行：试运行会留下一份 report.json，装着它本来要写的每一行；--apply 只写附文件，别的什么都不做。",
      groups:
        "按 PE-Spatial 的视觉相似度把数据集里的图片分组，写出 groups.json 清单。\n\n" +
        "这是一件策展工具，不是训练的预处理步骤：它按画师把几乎相同的图片聚在一起，好让 GUI 的数据集页可以按分组筛选，除此之外什么都不写。两张图在每格下限 --cell-match-min 之下、match_frac 达到 --match-frac-min 时归为一组。重跑会复用共享的 PE-Spatial 特征缓存，所以重新调阈值很便宜。",
      masks_sam:
        "SAM3 掩码，写到 workspace/masks_sam/。\n\n" +
        "--masks 是一组区域，每一行是角色（保留/排除）、种类（文本/软提示）和值。只训练保留的区域，其余全部掩掉；排除的区域再从中去掉（没有保留时就从整张图里去掉）。文本是走 SAM3 文本编码器的提示词（如 speech bubble），软提示是替代其输出的学出来的提示文件（.safetensors）。默认是一行用自带软提示保留主体；那个文件不在时改用文本提示词 girl。",
      masks_merge:
        "把多个来源的掩码按像素取最小值合并（掩码区域的并集）。\n\n" +
        "以 (rel_dir, name) 为键合并，所以各输入里相对路径相同的掩码会碰到一起；嵌套的结构在 --output-dir 下原样保留。输入目录不存在是跳过而不是报错 —— 默认的输入是某一个生成器的树，第二棵树（手绘的掩码、另一个工具的输出）只要列在旁边就行。",
      export:
        "把工作区发布到训练器读取的路径。\n\n" +
        "这是本包里唯一写到 workspace/ 之外的操作：缩放后的图片、掩码和标注都会复制到 --out 之下。\n\n" +
        "默认试运行。--apply 会真的复制，并且对每一行重新对照目的地判断，所以试运行之后被改过的文件会被报告而不是被覆盖。把一次导出收回去靠的是 GUI 的 Undo，不是这里的某个开关。",
    },
    notes: {
      resize: "在每个读取缩放树的阶段之前自动运行。这里的默认值对它们全都生效。",
      autotag:
        "把 revised 标注写在缩放树下；master 只在缺少时读取，从不改动。missing 会跳过标注已经说到的图片。",
      correct: "就地校正 revised 标注；master 只在还没有 revised 的图片上读取，从不改动。",
      drop_groups:
        "从 revised 标注中删除所选分组，其余一律不动；Danbooru KB 不认识的标签不会被删。master 只在还没有 revised 的图片上读取，从不改动。",
      ocr: "把 {stem}.ocr.txt 写进 OCR 树，布局与缩放树一致。不读也不写任何标注。",
      export:
        "唯一写到工作区之外的阶段：运行会复制到训练器读取的那棵树，已经一样的就跳过。Undo 能还原它覆盖掉的文本；被替换的像素无法撤销。",
    },
    run: "运行",
    runBatch: "批量运行",
    undo: "撤销",
    cancel: "中止",
    aim: (rel) => `仅 ${rel}`,
    noImage: "请先在侧栏选择一张图片",
    batchHint: "设置里 path_pattern 匹配到的每一张图片",
    promote: "移入数据集",
    promoteHint:
      "Export 导出的是数据集，不导出临时区。先把临时区的图片及其标注、蒙版和 OCR 移入数据集，再在那里运行 Export",
    undoHint: "把上一次运行写下的标注放回去",
    missingModels: (n) => `↓ 缺 ${n} 个模型`,
    missingModelsHint: (names) =>
      `尚未下载：${names}。第一次 Run 会自行获取 — 这个按钮只是把等待挪到你挑好的时刻。`,
    noStages: "没有阶段。",
    unavailable: (title, error) => `${title} 不可用：${error}`,
    reinstall: "重新安装：",
  },
  form: {
    options: "选项",
    onePerLine: "每行一个",
    reset: "恢复默认值",
    advanced: (n) => `▸ 高级 (${n})`,
    advancedHide: "▾ 高级",
    advancedHint: "每次运行几乎不会改动的参数",
    advancedDirty: (n) => `已折叠的 ${n} 项不是默认值`,
    maskRoles: { keep: "保留", ignore: "排除" },
    maskKinds: { text: "文本", soft: "软提示" },
    maskRoleHint: "保留：只训练保留的区域 / 排除：这块区域不计入损失",
    maskKindHint:
      "文本：像 speech bubble 这样的 SAM3 提示词 / 软提示：学出来的提示文件（.safetensors）",
    maskTextPlaceholder: "SAM3 提示词（例：speech bubble）",
    maskSoftPlaceholder: "软提示 .safetensors 路径",
    maskRemove: "去掉这个掩码",
    maskAdd: "+ 添加掩码",
    maskEmpty: "没有掩码 —— 运行时回到保留主体的默认值",
  },
  runner: {
    nothingToUndo: "没有可撤销的内容",
    nothingApplied: "还没有运行过 — Undo 撤销的是一次运行写下的内容",
    following: (id) => `正在运行 ${id}`,
    exit: (code) => `退出码 ${code}`,
    changed: (n) => `${n} 个文件已变更`,
    undoing: "撤销中…",
    undone: (restored, removed) => `已撤销：恢复 ${restored} 项，删除 ${removed} 项`,
    skipped: (what) => `— 跳过 ${what}`,
    logClosed: "日志流已关闭",
  },
  guide: {
    title: "指南书",
    loading: "正在读取指南书…",
  },
  job: {
    log: "日志",
    logHint: "任务输出的全部内容",
    title: "任务日志",
    empty: "还没有输出",
    of: (done, total) => `${done} / ${total}`,
    step: (index, total, label) => `步骤 ${index}/${total} · ${label}`,
    tail: (n) => `只显示最后 ${n} 行`,
  },
  downloads: {
    starting: "开始中…",
    finished: "下载完成",
  },
  update: {
    version: "版本",
    help: "面板会向 GitHub 查询最新发行版，并把结果缓存六小时 — 刷新页面不会每次都发出请求。更新会替换本服务器所在的环境：不会写入数据集，但完成后需要重启 GUI。",
    installed: "已安装",
    latest: "最新发行版",
    never: "尚未检查",
    viewRelease: "发行页 ↗",
    checking: "检查中…",
    checkNow: "立即检查",
    checkedAt: (when) => `已于 ${when} 检查`,
    checkFailed: (err) => `检查失败：${err}`,
    state: {
      current: "已是最新",
      available: "有可用更新",
      ahead: "比最新发行版更新",
      unknown: "版本未知",
    },
    auto: "启动时检查更新",
    autoHint: "关闭后只有按下[立即检查]才会询问 GitHub。",
    releaseNotes: "发行说明",
    install: "安装方式",
    installKind: {
      "uv-tool": "由 install.sh 装成独立的 uv tool 环境 — 可从这里更新。",
      checkout: "正运行在仓库的 git 检出目录中。",
      bundled: "随启动本面板的应用一起附带，版本是该应用锁定的发布版。",
      other: "由 uv tool 以外的方式装进这个环境。",
    },
    warning:
      "更新会替换 GUI 所在的环境。在重启 anime-tools-gui 之前启动的阶段可能找不到自己的文件。",
    restart: "更新已安装 — 请重启 anime-tools-gui。",
    updateTo: (tag) => `更新到 ${tag}`,
    upToDate: "已经是最新发行版",
    nothingToDo: "没有可安装的内容",
    withHost: "随主程序的更新一起到来",
    updating: "更新中…",
    starting: "开始中…",
    installedOk: "更新已安装",
  },
};

export default zh;
