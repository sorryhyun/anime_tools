import type { Dict } from "./en";

const ko: Dict = {
  langName: "한국어",
  common: {
    cancel: "취소",
    save: "저장",
    close: "닫기",
    browse: "찾아보기 (홈 기준 상대 경로)",
    on: "켜짐",
    off: "꺼짐",
    running: "실행 중",
    downloading: "내려받는 중",
    installed: "설치됨",
    missing: "없음",
    present: "있음",
    dragToResize: "드래그해서 크기 조절",
    revealFile: "이 파일을 파일 관리자에서 보기",
    revealDir: "이 폴더를 파일 관리자에서 열기",
    revealFailed: "호스트에 열 수 있는 파일 관리자가 없습니다",
  },
  header: {
    images: (n, root) => `${root}에 이미지 ${n}장`,
    noToken: "⚠ HF 토큰 없음",
    noTokenHint: "태거 백본과 SAM3는 허브에서 승인이 필요합니다 — 설정에서 토큰을 넣으세요",
    showSidebar: "데이터셋 사이드바 열기",
  },
  menu: {
    open: "설정과 상태",
    settings: "⚙ 설정…",
    advanced: "고급",
    models: "모델과 가중치",
    update: "업데이트",
    updateReady: "새 버전",
    hfToken: "HF 토큰",
    notSet: "⚠ 미설정",
    guidebook: "📖 가이드북",
    showHelp: "설명 전부 보이기",
    language: "언어",
  },
  help: {
    hide: "설명 숨기기",
    show: "설명 보기",
    showWarn: "설명 보기 (이 스테이지에는 경고가 있습니다)",
  },
  tree: {
    modeTree: "폴더",
    modeTreeHint: "데이터셋이 저장된 폴더 구조",
    modeGroups: "그룹",
    modeGroupsHint: "Groups 스테이지가 찾아낸 근접 쌍 묶음",
    modeTemp: "임시",
    modeTempHint:
      "창에 끌어다 놓은 이미지 — workspace/_temp에 보관되고, 스테이지도 그 안에서 돌며, Export는 내보내지 않습니다. Delete 키로 열린 이미지를 지웁니다",
    tempEmpty: "이미지나 폴더를 창에 끌어다 놓으면 여기서 열립니다.",
    tempClear: "임시 영역 전부 지우기",
    tempClearArmed: "한 번 더 누르면 놓은 이미지와 그것으로 돌린 결과가 모두 지워집니다",
    tempClearConfirm: "지울까요?",
    uploading: (done, total) => `올리는 중 ${done}/${total}…`,
    rescan: "데이터셋 다시 훑기",
    collapse: "사이드바 접기",
    filter: "필터…",
    scanning: "훑는 중…",
    reading: "읽는 중…",
    noImages: "조건에 맞는 이미지가 없습니다.",
    noRoot: "큐레이션 홈에 {0}이(가) 없습니다. ⚙ 설정에서 루트를 데이터셋으로 지정하세요.",
    truncated: (shown, total) => `${total}개 중 ${shown}개 표시 — 필터로 좁히세요`,
    more: (n) => `+ ${n}개 더`,
    capMaster: "master — 손으로 쓴 캡션; 편집은 workspace/master 에 저장됩니다",
    capRevised: "revised — workspace/resized, 스테이지 출력",
    capVariants: "variants — .variants.txt, 자동 생성이라 읽기 전용",
    onDisk: "디스크에 있음",
    capMissing: "없음",
    flagPending: "마지막 실행이 이 이미지를 바꿨습니다",
    flagResized: "resized — workspace/resized에 이 이미지가 있습니다",
    flagMask: "마스크 있음",
    flagOcr: "텍스트 있음 — OCR 스테이지가 이 이미지에서 텍스트 박스를 찾았습니다",
    flagExcluded:
      "제외됨 — 파일이 workspace/_excluded로 옮겨졌고, resize가 건너뛰며, 내보내기는 _excluded/ 아래에 발행합니다",
    root: "(최상위)",
    group: (id) => `그룹 ${id}`,
    groupHint: (id, cos) => `묶음 ${id} — 쌍별 CLS 코사인 평균 ${cos}`,
    ungrouped: "묶이지 않음",
    noManifest: "아직 {0}이(가) 없습니다 — 독에서 {1}을(를) 실행한 뒤 다시 오세요.",
    buildGroups: "Groups › Build groups",
    staleLabel: "예전 매니페스트",
    staleHint: "— 지금의 그룹 판정 기준을 반영하려면 다시 만드세요.",
    clustersNothing: "{0}이(가) 이 목록에서는 아무것도 묶지 못합니다",
    builtFrom: " — {0}을(를) 대상으로 만들어졌습니다",
  },
  item: {
    loading: "불러오는 중…",
    pick: "왼쪽에서 이미지를 고르세요.",
    keys: "↑/↓ 또는 j/k로 이미지 이동 · shift/⌘/Ctrl+클릭으로 여러 장 비교 · ⌘/Ctrl+Enter로 캡션 저장",
    views: {
      image: "원본",
      overlay: "마스크",
      ocr: "텍스트 박스",
    },
    overlayHint: "학습에서 빠지는 영역을 이미지 위에 분홍색으로 표시합니다",
    overlayNeeds: "이미지와 마스크가 모두 있어야 합니다",
    notGenerated: "생성되지 않음",
    noOverlay: "이 이미지에는 겹쳐 볼 것이 없습니다",
    noView: (view) => `이 이미지에는 ${view}이(가) 없습니다`,
    readOnly: "읽기 전용",
    /** {0}은 하한값, 예: "0.50 MP". 픽셀 수 칩에 붙습니다. */
    zoomHint: "⌘/Ctrl+스크롤로 확대 · 드래그로 이동 · 더블클릭하면 원래 크기",
    exclude: "제외",
    excludeHint:
      "이 이미지를 파이프라인에서 빼냅니다: 리사이즈본·마스크·OCR 사이드카가 workspace/_excluded로 옮겨지고, 이후 resize가 건너뛰며, 내보내기는 트레이너가 읽는 트리 대신 <out>/_excluded에 발행합니다. 원본 이미지와 master 캡션은 건드리지 않습니다.",
    restore: "되돌리기",
    restoreHint:
      "모든 파일을 원래 트리로 되돌리고 대장에서 이 이미지를 지웁니다. 스테이지들이 다시 보게 됩니다.",
    excluded: "제외됨",
    /** {0}은 제외한 시각, 이미 서식이 적용된 문자열. */
    excludedAt: (when: string) => `${when}에 파이프라인에서 제외됨`,
    /** {0}은 workspace/_excluded로 옮겨진 파일 수. */
    excludedFiles: (n: number) => `workspace/_excluded에 파일 ${n}개`,
    /** 원래 자리가 이미 차 있어 남겨둔 파일. */
    excludeKept: (n: number) =>
      `파일 ${n}개는 _excluded에 남았습니다 — 원래 경로가 이미 차 있습니다`,
  },
  compare: {
    title: (n) => `이미지 ${n}장`,
    hint: "shift+클릭으로 범위 넓히기 · ⌘/Ctrl+클릭으로 한 장씩 넣고 빼기 · Esc로 닫기",
    open: "이 이미지만 열기",
    noCaption: "아직 캡션 없음",
    more: (n) => `+ ${n}장 더 있음 — 보려면 고른 범위를 좁히세요`,
    modes: { grid: "격자", slider: "슬라이더", diff: "차이" },
    modeHint: "두 이미지를 비교하는 방식: 나란히, 선으로 밀어 겹쳐 보기, 픽셀 차이",
    swap: "왼쪽과 오른쪽 바꾸기",
    sliderHint: "선을 드래그해 두 이미지를 오가며 보기 · Ctrl/⌘+스크롤로 확대, 드래그로 이동",
    diffHint: "검은색은 동일, 밝을수록 차이가 큼 · Ctrl/⌘+스크롤로 확대",
    gainHint: "차이를 증폭 — 255 중 몇 단계 차이는 ×1에서 검게 보입니다",
    diffStats: (mean, changed, threshold, size) =>
      `평균 |Δ| ${mean}% · 픽셀의 ${changed}%가 ${threshold}/255 넘게 다름 · ${size} 기준`,
    alignCrop: (a, b, left) =>
      `크기가 다릅니다 (${a} / ${b}) — ${left ? "왼쪽" : "오른쪽"} 이미지를 다른 쪽 비율에 맞춰 가운데를 잘랐습니다 (버킷 리사이즈와 같은 방식)`,
    alignStretch: (a, b) =>
      `크기가 다릅니다 (${a} / ${b}) — 자르는 것보다 잘 맞아서 오른쪽 이미지를 왼쪽 이미지의 틀에 맞춰 늘렸습니다`,
  },
  drop: {
    title: "놓으면 임시에서 열립니다",
    hint: "workspace/_temp로 복사됩니다 — 데이터셋은 건드리지 않습니다",
  },
  ocr: {
    title: "이미지 속 텍스트",
    /** {0} is how many lines were recognized. */
    count: (n: number) => `${n}줄`,
    readOnly: "OCR 스테이지가 생성함",
    /** The seq badge, the header count and the preview tab: the boxes the
        detector drew, over the resized copy they were read from. */
    boxesHint: "스테이지가 읽은 이미지 위에 모든 줄의 박스를 그립니다",
    boxesNeeds: "이 텍스트를 읽은 리사이즈본이 필요합니다",
    /** {0} is the line's seq number. The hint on one line's badge. */
    showBox: (seq: number) => `${seq}번 줄을 이미지 위에 표시 — 다시 누르면 전체`,
    /** Under the picture while every box is drawn. {0} is how many. */
    boxesAll: (n: number) => `스테이지가 읽은 이미지 위의 텍스트 박스 ${n}개`,
    /** Under the picture while one line is drawn alone. {0} is its seq. */
    boxesOne: (seq: number) => `${seq}번 줄만 표시 — 뱃지를 다시 누르면 전체`,
    weak: "캡션 제외",
    weakHint:
      "검출 신뢰도 또는 글자 크기 하한에 미달합니다. 사이드카에는 남지만 Export의 --combine_ocr이 캡션에 넣지 않습니다.",
    /** The row's hint: {0} is the detector's confidence in the box, {1} the reader's in the text
        (either 0 when nothing stood behind it). */
    scores: (det: number, read: number) =>
      `박스 ${det.toFixed(2)} · 판독 ${read.toFixed(2)} · 이미지 안에서의 좌측 상단 좌표(픽셀)`,
  },
  caption: {
    master: "master",
    history: "history",
    revised: "revised",
    variants: "variants",
    where_master: "손으로 쓴 캡션; 스테이지는 읽기만 합니다",
    where_history: "이 캡션이 예전에 하던 말 — 덮어쓴 실행 직전의 내용입니다",
    where_revised: "스테이지 출력; 다음 실행이 고쳐 쓰면서 지금 이 글은 버전으로 남깁니다",
    where_variants:
      "생성된 파일 — v0이 손대지 않은 revised 캡션입니다. 여기서 손으로 고친 내용은 덮어써집니다",
    diffHere: "마지막 실행이 이 버전을 고쳐 썼습니다",
    diffElsewhere: (kind: string) => `마지막 실행은 ${kind}을(를) 고쳐 썼습니다 — 열기`,
    new: "신규",
    revert: "되돌리기",
    save: "저장",
    saveHint: "⌘/Ctrl+Enter",
    empty: "아직 캡션 파일이 없습니다 — 입력하고 저장하세요",
    saved: "저장됨 — 이전 글은 위쪽 버전으로 남았습니다; 이어서 트레이너의 TE 재인코딩을 돌리세요",
    savedStale:
      "저장됨 — .variants.txt가 오래되었습니다; correct와 트레이너의 TE 재인코딩을 다시 돌리세요",
    noCaption: "캡션 없음",
    noHistory: "기록된 변경 없음 — 이 캡션은 한 번만 쓰였습니다",
    tags: (n) => `태그 ${n}개`,
    clauses: (n) => `절 ${n}개`,
    unsaved: "저장하지 않은 미리보기",
    lookUpHint: "태그를 더블클릭하면 뜻을 찾아봅니다",
    bag: "태그 묶음",
    groups: "그룹",
    groupsHint: "태그 그룹 스테이지가 어느 그룹으로 지울지에 따라 태그마다 색을 칠합니다",
    groupNone: "그룹 없음",
    groupNoneHint: "Danbooru KB가 모르는 태그라 어떤 그룹으로도 지워지지 않습니다",
    groupSolo: "이 그룹만 보기 — 다시 누르면 전부",
    groupsNoKb: "태그 그룹을 보려면 Danbooru 태그 KB가 필요합니다 — 설정 › 모델에서 받기",
  },
  analysis: {
    badge: "분석",
    badgeHint:
      "인물 위치 태깅 스테이지가 이 이미지에서 마지막으로 본 것: 잘라낸 인스턴스 마스크와 각각에 대해 한 말",
    position: "인물 위치 태깅",
    audit: "다중 시점 점검",
    proposed: "제안됨",
    detected: (n, expected) =>
      expected == null ? `${n}명 검출` : `${n}명 검출 / 캡션에는 ${expected}명`,
    noTags: "태그 없음",
    moved: "태그 뭉치에서 옮긴 것:",
    witnesses: "근거:",
    suggested: "제안 태그:",
    auditFacts: (mv, people, agree) =>
      `multiple views ${mv} · 인원 수 ${people} · 동일 인물 일치도 ${agree}`,
    where: "위치 리포트 옆에 이미지별로 남습니다. 이 이미지를 다시 돌리면 바뀝니다",
  },
  diff: {
    written: "기록됨",
    changed: "변경 내용",
    from: (before, after) => `${before} → ${after}`,
    by: (stage) => `${stage} 실행 결과`,
    lastRun: "마지막 실행",
    onDisk: "디스크에 있음",
    stale: "지나간 내용",
    staleHint: "이 실행 이후 캡션이 바뀌었습니다 — 지금 내용은 위 편집기에 있습니다",
    reordered: "태그는 같고 순서만 바뀌었습니다 — 아래 본문을 보세요.",
  },
  tag: {
    what: (tag) => `"${tag}"이(가) 무엇인가요?`,
    posts: (n) => `게시물 ${n}개`,
    close: "닫기 (Esc)",
    looking: "찾는 중…",
    notInstalled:
      "Danbooru 태그 KB가 아직 없습니다. 캡션 교정이 태그를 대조하는 기준이자, 이 패널이 읽는 자료입니다.",
    getIt: "설정 › 모델에서 받기",
    unknown: "Danbooru 태그가 아닙니다 — Anima 품질 태그, 위치 구문, 또는 오타입니다.",
    noDescription: "이 태그에는 위키 설명이 없습니다.",
    matchedAs: (name) => `“${name}”(으)로 찾았습니다.`,
  },
  picker: {
    title: "경로 고르기",
    use: "이 폴더 사용",
  },
  settings: {
    paneTitle: {
      general: "설정",
      advanced: "고급 설정",
      models: "모델 & 가중치",
      update: "업데이트",
    },
    home: "홈",
    modelsDir: "모델 폴더",
    roots: "데이터셋 루트",
    rootsHelp:
      "큐레이션 홈 기준 경로입니다; 트리들은 같은 상대 경로로 이어집니다. 도구는 워크스페이스에만 씁니다 — {0}은 Export만 건드립니다.",
    rootHelp: {
      src: "입력 — 원본 이미지와 손으로 쓴 master 캡션; 절대 쓰지 않습니다",
      master: "워크스페이스 — 수정한 master 캡션",
      dst: "워크스페이스 — 리사이즈된 이미지, derived 캡션, .variants.txt",
      masks: "워크스페이스 — {stem}_mask.png, 원본 하위 폴더 구조를 그대로 따릅니다",
      out: "출력 — Export가 내보내는 곳; 트레이너가 읽는 트리",
    },
    rootMissing: "없음 — ",
    stageDefaults: "스테이지 기본값",
    stageDefaultsHelp:
      "이 값을 받는 모든 스테이지에 채워지므로 각 폼이 다시 묻지 않습니다. 비워 두면 CLI 자체 기본값을 씁니다. {0}는 일부러 없습니다: 스테이지마다 알아서 잡습니다. {1}는 자기 플래그가 없는 유일한 값입니다: 스테이지마다 그 아래 자기 폴더({2}, {3})를 쓰므로, 루트를 옮기면 전부 함께 옮겨지면서도 두 스테이지가 한 리포트를 가리키는 일이 없습니다 — 큐레이션 감사 적용도 여기서 감사 리포트를 다시 읽습니다.",
    reportRootHint: "각 스테이지의 report.json이 떨어지는 곳 — 비우면 dst 루트 옆",
    maskRootHint: "각 생성기의 마스크 트리가 떨어지는 곳 — 비우면 병합이 채우는 masks 루트 옆",
    preprocessHelp:
      "스테이지가 다루는 바로 그 이미지들에 대해 돌아가므로, 이미지 하나만 Apply하면 그 이미지만 리사이즈됩니다. 이미 최신인 이미지는 건너뛰므로 다시 돌려도 거의 공짜입니다. 단계 값은 트레이너의 {0}와 맞아야 합니다.",
    hf: "Hugging Face",
    token: "토큰",
    tokenPlaceholder: "hf_… (huggingface_hub이 저장하며, 다시 보여주지 않습니다)",
    tokenHelp:
      "태거 백본과 SAM3 가중치는 허브에서 승인이 필요합니다 — 첫 실행에 읽기 권한 토큰이 필요합니다.",
    models: "모델",
    modelsHelp:
      "모든 스테이지는 처음 쓸 때 필요한 것을 스스로 받습니다 — 이 버튼은 그 기다림과 승인 거절을, 당신이 고른 순간으로 옮길 뿐입니다. 내려받기도 작업으로 돌아갑니다: 한 번에 하나씩이고, 스테이지 바가 아니라 여기에 보고하므로 이 창을 열어 둔 채로 둘 수 있습니다.",
    downloadAll: (n) => `없는 모델 ${n}개 모두 받기`,
    allInstalled: "모든 모델이 설치되어 있습니다",
    download: "받기",
    redownload: "다시 받기",
    downloadingRow: "받는 중…",
    downloadPack: "팩 받기",
    redownloadPack: "팩 다시 받기",
    gated: "승인 필요 — 위 토큰과 같은 계정으로 {0}.",
    gatedLink: "약관에 동의",
  },
  stage: {
    panels: {
      Resize: "리사이즈",
      Autotag: "자동 태깅",
      Curate: "캡션 정리",
      OCR: "OCR 태깅",
      Groups: "그룹화",
      Masks: "마스크",
      Export: "내보내기",
    },
    titles: {
      resize: "버킷 크기로 리사이즈",
      autotag: "캡션 자동 태깅",
      position: "인물 위치 태깅",
      correct: "태그 교정",
      drop_groups: "태그 그룹 제거",
      audit: "다중 시점 점검",
      ocr: "이미지 속 글자 인식",
      groups: "유사 이미지 그룹화",
      masks_sam: "SAM3 마스크",
      masks_merge: "마스크 합치기",
      export: "워크스페이스 내보내기",
    },
    shorts: {
      position: "인물 위치 태깅",
      correct: "태그 교정",
      drop_groups: "태그 그룹",
      audit: "점검",
      masks_sam: "설정",
      masks_merge: "합치기",
    },
    docs: {
      resize:
        "캡션 master를 모든 스테이지가 읽는 버킷 해상도 트리로 리사이즈합니다.\n\n" +
        "다른 스테이지는 모두 --dst 아래를 훑기 때문에, --src 에만 있는 이미지는 그들에게 보이지 않습니다. 각 이미지는 가장 적게 줄어드는 --target_res 단계로 들어가고, 그 단계의 토큰 대역 안에서 원래 비율을 지킵니다. 기하는 트레이너의 make preprocess-resize와 같으므로, 어느 쪽이 먼저 돌든 나머지 한쪽은 건너뜁니다.\n\n" +
        "항상 씁니다. 드라이런이 없고, 이미 목표 버킷에 있는 이미지는 다시 디코드하지 않고 건너뜁니다. glob은 --src 기준으로 맞춥니다.",
      autotag:
        "Anima Tagger로 데이터셋에 태그를 달아 revised 캡션을 씁니다.\n\n" +
        "리사이즈된 트리를 훑으며 이미지마다 캡션을 제안합니다. --mode는 셋 중 하나입니다: missing(어떤 캡션도 설명하지 않는 이미지, 기본값), merge(절은 그대로 두고 새 태그만 덧붙이기), overwrite(캡션을 통째로 교체). 읽는 캡션은 revised이고 없으면 master로 넘어가며, 쓰는 캡션은 언제나 revised입니다. 그때 밀려난 텍스트는 {stem}.history.txt 버전으로 남습니다.\n\n" +
        "기본은 드라이런이고 --apply가 씁니다. TE 캐시는 낡아도 겉보기에는 멀쩡하므로, 실제로 적용한 뒤에는 make preprocess-te를 이어서 도세요.",
      position:
        "여러 인물이 있는 캡션을 위치 절로 다시 씁니다 (SAM3 + Anima Tagger).\n\n" +
        "리사이즈된 데이터셋 위에서 검출 → 정렬 → 자르고 지우기 → 태깅 → 조합 순으로 돌며, 귀속되는 태그를 평평한 태그 뭉치에서 자기 절로 옮깁니다(--flatten이 그 역방향 패스입니다). 절은 --dst 아래 revised 캡션에만 붙고, 캡션 master에는 손대지 않습니다. docs/position_captions.md를 보세요.\n\n" +
        "기본은 드라이런이고 --apply가 씁니다. 이때 낡은 .variants.txt 사이드카를 지우므로, 뒤이어 TE 재인코딩을 도세요.",
      correct:
        "리사이즈된 전처리 이미지 옆에 교정한 캡션을 씁니다.\n\n" +
        "revised 캡션을 제자리에서 교정하고, revised가 아직 없는 이미지에 대해서만 master를 읽습니다. 변형 사이드카는 선택입니다. 항상 씁니다: 드라이런도 리포트도 없습니다.",
      drop_groups:
        "revised 캡션에서 태그 그룹(작가, 의상, 조명 등)을 통째로 지웁니다.\n\n" +
        "잘라내기만 합니다: 남은 태그는 제자리를 지키고 아무것도 더하지 않습니다 — 버킷 정렬도, 트리거 워드도, @no-artist도 없습니다. 그것은 같은 제거 둘레에서 Correct가 하는 일입니다. 화풍이나 콘셉트 LoRA에서, 지운 태그가 대신 설명했을 것을 트리거 워드가 배우게 하려는 스테이지입니다. Danbooru KB가 모르는 태그는 절대 지우지 않습니다. revised 캡션을 읽고, revised가 없는 이미지에서만 master를 읽으며, master는 편집하지 않습니다.\n\n" +
        "기본은 드라이런이고 --apply가 씁니다. 뒤이어 TE 재인코딩을 도세요.",
      audit:
        "1girl 캡션 중 사실은 한 인물의 여러 시점인 이미지를 점검합니다.\n\n" +
        "위치 스테이지가 single-subject로 건너뛴 이미지를 훑어, girl 프롬프트가 인물을 둘 이상 찾아내는 이미지를 모두 보고합니다. docs/multiview_audit.md를 보세요. 위치 스테이지는 --multiview_audit로 이 점검을 자기 첫 단계로 돌리며, 보통은 그쪽이 들어오는 길입니다.\n\n" +
        "기본은 드라이런이고, --apply는 빠진 태그를 --dst 아래 revised 캡션에 씁니다. master에는 쓰지 않습니다. 뒤이어 TE 재인코딩을 도세요.",
      ocr:
        "이미지마다 그 안의 글자를 읽어 무엇이라고 쓰여 있는지 기록합니다.\n\n" +
        "리사이즈된 트리를 훑으며 AnimeText 검출기(anime_tools.ocr.animetext, torch 위의 YOLO12. 첫 사용 때 54 MB를 받고, 가중치가 GPL-3.0이라 패키지에 넣지 않습니다)로 글자 블록마다 상자를 치고, 만화 VL 리더(anime_tools.ocr.reader, 손으로 그린 효과음에 파인튜닝한 PaddleOCR-VL-1.6. torch, 첫 사용 때 약 2.8 GB)로 그 상자를 모두 읽어 {stem}.ocr.txt를 OCR 트리에 리사이즈된 트리와 같은 구조로 씁니다. 캡션은 읽지도 쓰지도 않으므로 뒤에 TE 재인코딩이 필요 없습니다.\n\n" +
        "말풍선 대사와 그림 위에 그려진 효과음을 검출기 하나가 함께 잡습니다. 상자 하나의 읽기가 곧 한 줄이므로, 디코드 가드가 물리친 읽기는 그 상자째 버려집니다. --mask_dir을 주면 어떤 상자도 덮지 않은 텍스트 마스크 성분까지 따로 한 줄로 읽습니다(det 0.000). 줄마다 검출기의 상자 신뢰도(det)와 리더의 평균 토큰 신뢰도(score)가 붙습니다.\n\n" +
        "기본은 드라이런입니다. 드라이런은 썼을 모든 줄을 담은 report.json을 남기고, --apply는 사이드카를 쓰는 것 말고는 아무것도 하지 않습니다.",
      groups:
        "PE-Spatial 시각 유사도로 데이터셋 이미지를 묶어 groups.json 매니페스트를 만듭니다.\n\n" +
        "학습 전처리가 아니라 큐레이션 도구입니다: 작가별로 거의 같은 이미지들을 묶어 GUI 데이터셋 탭에서 그룹으로 걸러 볼 수 있게 할 뿐, 다른 것은 쓰지 않습니다. 두 이미지는 셀별 하한 --cell-match-min에서 match_frac가 --match-frac-min 이상일 때 묶입니다. 다시 돌리면 공유 PE-Spatial 특징 캐시를 재사용하므로 임계값을 다시 맞추는 일은 쌉니다.",
      masks_sam:
        "SAM3 마스크를 workspace/masks_sam/ 에 씁니다.\n\n" +
        "--masks는 영역의 목록이고, 한 줄이 역할(남김/제외)과 종류(텍스트/소프트)와 값입니다. 남김 영역만 학습하고 그 밖은 모두 가립니다. 제외 영역은 거기서 다시 빠집니다(남김이 없으면 이미지 전체에서 빠집니다). 텍스트는 SAM3 텍스트 인코더를 거치는 프롬프트(speech bubble 등)이고, 소프트는 그 출력을 대신하는 학습된 프롬프트 파일(.safetensors)입니다. 기본값은 동봉된 소프트 프롬프트로 인물을 남기는 한 줄이고, 그 파일이 없으면 텍스트 프롬프트 girl로 대신합니다.",
      masks_merge:
        "여러 곳의 마스크를 픽셀별 최솟값으로 합칩니다(가려진 영역의 합집합).\n\n" +
        "(rel_dir, name)을 키로 합치므로 입력마다 같은 상대 경로에 있는 마스크가 서로 만납니다. 중첩된 구조는 --output-dir 아래에 그대로 남습니다. 없는 입력 디렉터리는 오류가 아니라 건너뜀입니다 — 기본 입력은 생성기 한 곳의 트리이고, 두 번째 트리(손으로 칠한 마스크, 다른 도구의 출력)는 그 옆에 적어 두기만 하면 됩니다.",
      export:
        "워크스페이스를 트레이너가 읽는 경로로 내보냅니다.\n\n" +
        "이 패키지에서 workspace/ 바깥에 쓰는 유일한 작업입니다: 리사이즈된 이미지와 마스크와 캡션이 --out 아래로 복사됩니다.\n\n" +
        "기본은 드라이런입니다. --apply는 실제로 복사하면서 모든 줄을 목적지와 다시 견주므로, 드라이런 뒤에 편집된 파일은 덮이지 않고 보고됩니다. 내보낸 것을 되무르는 일은 여기 플래그가 아니라 GUI의 Undo입니다.",
    },
    notes: {
      resize:
        "리사이즈된 트리를 읽는 모든 스테이지 앞에서 자동으로 실행됩니다. 여기 기본값이 그 모두에 적용됩니다.",
      autotag:
        "revised 캡션을 리사이즈된 트리 아래에 씁니다. master는 없을 때 대신 읽을 뿐 편집하지 않습니다. missing은 이미 캡션이 설명하는 이미지를 건너뜁니다.",
      correct:
        "revised 캡션을 제자리에서 교정합니다. master는 revised가 없는 이미지에서만 읽고, 편집하지 않습니다.",
      drop_groups:
        "고른 그룹을 revised 캡션에서 지우고 그 밖에는 아무것도 옮기지 않습니다. Danbooru KB가 모르는 태그는 지우지 않습니다. master는 revised가 없는 이미지에서만 읽고, 편집하지 않습니다.",
      ocr: "{stem}.ocr.txt를 리사이즈된 트리와 같은 구조로 OCR 트리에 씁니다. 캡션은 읽지도 쓰지도 않습니다.",
      export:
        "워크스페이스 바깥에 쓰는 유일한 스테이지입니다. 실행하면 트레이너가 읽는 트리로 복사하고, 이미 같은 것은 건너뜁니다. Undo는 덮어쓴 텍스트를 되돌리지만, 교체된 픽셀은 되돌릴 수 없습니다.",
    },
    run: "실행",
    runBatch: "일괄 실행",
    undo: "되돌리기",
    cancel: "중단",
    aim: (rel) => `${rel} 하나만`,
    noImage: "먼저 사이드바에서 이미지를 고르세요",
    batchHint: "설정의 path_pattern이 가리키는 모든 이미지",
    promote: "데이터셋으로 옮기기",
    promoteHint:
      "Export는 데이터셋을 내보내고 임시 영역은 내보내지 않습니다. 임시 영역의 이미지와 그 캡션, 마스크, OCR을 데이터셋으로 옮긴 뒤 거기서 Export를 실행하세요",
    undoHint: "마지막 실행이 쓴 캡션을 되돌립니다",
    missingModels: (n) => `↓ 모델 ${n}개 없음`,
    missingModelsHint: (names) =>
      `아직 받지 않음: ${names}. 첫 실행이 알아서 받습니다 — 이 버튼은 그 기다림을 당신이 고른 순간으로 옮길 뿐입니다.`,
    noStages: "스테이지가 없습니다.",
    unavailable: (title, error) => `${title}을(를) 쓸 수 없습니다: ${error}`,
    reinstall: "다시 설치:",
  },
  form: {
    options: "옵션",
    onePerLine: "한 줄에 하나씩",
    reset: "기본값으로 되돌리기",
    advanced: (n) => `▸ 고급 (${n})`,
    advancedHide: "▾ 고급",
    advancedHint: "실행할 때마다 바꿀 일은 거의 없는 값들",
    advancedDirty: (n) => `접혀 있는 값 ${n}개가 기본값이 아닙니다`,
    maskRoles: { keep: "남김", ignore: "제외" },
    maskKinds: { text: "텍스트", soft: "소프트" },
    maskRoleHint: "남김: 남긴 영역만 학습합니다 / 제외: 이 영역은 손실에서 빠집니다",
    maskKindHint:
      "텍스트: speech bubble 같은 SAM3 프롬프트 / 소프트: 학습된 프롬프트 파일(.safetensors)",
    maskTextPlaceholder: "SAM3 프롬프트 (예: speech bubble)",
    maskSoftPlaceholder: "소프트 프롬프트 .safetensors 경로",
    maskRemove: "이 마스크 빼기",
    maskAdd: "+ 마스크 추가",
    maskEmpty: "마스크 없음 — 실행하면 인물을 남기는 기본값으로 돌아갑니다",
  },
  runner: {
    nothingToUndo: "되돌릴 것이 없습니다",
    nothingApplied: "아직 실행한 것이 없습니다 — Undo는 실행이 쓴 내용을 되돌립니다",
    following: (id) => `${id} 실행 중`,
    exit: (code) => `종료 코드 ${code}`,
    changed: (n) => `파일 ${n}개 변경`,
    undoing: "되돌리는 중…",
    undone: (restored, removed) => `되돌림: ${restored}개 복원, ${removed}개 삭제`,
    skipped: (what) => `— 건너뜀 ${what}`,
    logClosed: "로그 스트림이 닫혔습니다",
  },
  guide: {
    title: "가이드북",
    loading: "가이드북을 읽는 중…",
  },
  job: {
    log: "로그",
    logHint: "작업이 출력한 내용 전체",
    title: "작업 로그",
    empty: "아직 출력이 없습니다",
    of: (done, total) => `${done} / ${total}`,
    step: (index, total, label) => `단계 ${index}/${total} · ${label}`,
    tail: (n) => `마지막 ${n}줄만 표시합니다`,
  },
  downloads: {
    starting: "시작하는 중…",
    finished: "내려받기 완료",
  },
  update: {
    version: "버전",
    help: "패널은 GitHub에 최신 릴리스를 묻고 그 답을 여섯 시간 동안 캐시합니다 — 새로고침이 곧 요청이 되지는 않습니다. 업데이트는 이 서버가 실행 중인 환경을 교체합니다. 데이터셋에는 아무것도 쓰지 않지만, 끝난 뒤에는 GUI를 다시 시작해야 합니다.",
    installed: "설치됨",
    latest: "최신 릴리스",
    never: "아직 확인하지 않음",
    viewRelease: "릴리스 페이지 ↗",
    checking: "확인하는 중…",
    checkNow: "지금 확인",
    checkedAt: (when) => `${when} 확인함`,
    checkFailed: (err) => `확인 실패: ${err}`,
    state: {
      current: "최신 상태",
      available: "업데이트 있음",
      ahead: "최신 릴리스보다 앞섬",
      unknown: "버전을 알 수 없음",
    },
    auto: "시작할 때 업데이트 확인",
    autoHint: "끄면 [지금 확인]을 누를 때만 GitHub에 물어봅니다.",
    releaseNotes: "릴리스 노트",
    install: "설치 형태",
    installKind: {
      "uv-tool": "install.sh가 만든 uv tool 환경입니다 — 여기서 업데이트합니다.",
      checkout: "저장소의 git 체크아웃에서 실행 중입니다.",
      bundled: "이 패널을 띄운 앱에 함께 들어 있으며, 그 앱이 고정한 릴리스로 설치되어 있습니다.",
      other: "uv tool이 아닌 다른 방법으로 이 환경에 설치되었습니다.",
    },
    warning:
      "업데이트는 GUI가 실행 중인 환경을 교체합니다. anime-tools-gui를 다시 시작하기 전에 시작한 스테이지는 파일을 찾지 못할 수 있습니다.",
    restart: "업데이트를 설치했습니다 — anime-tools-gui를 다시 시작하세요.",
    updateTo: (tag) => `${tag}(으)로 업데이트`,
    upToDate: "이미 최신 릴리스입니다",
    nothingToDo: "설치할 것이 없습니다",
    withHost: "본체 앱을 업데이트할 때 함께 받습니다",
    updating: "업데이트하는 중…",
    starting: "시작하는 중…",
    installedOk: "업데이트를 설치했습니다",
  },
};

export default ko;
