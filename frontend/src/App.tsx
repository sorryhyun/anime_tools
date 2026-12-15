import { batch, createEffect, on, Show } from "solid-js";
import { api } from "./api";
import { createConfig } from "./config";
import { createDataset } from "./dataset";
import { createDownloads } from "./downloads";
import { t } from "./i18n";
import { createLayout } from "./layout";
import { createRunner } from "./runner";
import { createStages } from "./stages";
import { createTemp } from "./temp";
import { createUpdates } from "./updates";
import type { Stage } from "./types";
import { CompareView } from "./components/CompareView";
import { DatasetTree } from "./components/DatasetTree";
import { Dock } from "./components/Dock";
import { DropZone } from "./components/DropZone";
import { Guidebook } from "./components/Guidebook";
import { Header } from "./components/Header";
import { Icon } from "./components/Icon";
import { ItemView } from "./components/ItemView";
import { JobBar, JobLog } from "./components/JobLog";
import { SettingsAdvanced } from "./components/SettingsAdvanced";
import { SettingsGeneral } from "./components/SettingsGeneral";
import { SettingsModels } from "./components/SettingsModels";
import { SettingsUpdate } from "./components/SettingsUpdate";
import { StagePanel } from "./components/StagePanel";
import { TagLens } from "./components/TagLens";

/** Wiring only: creates the state modules and hands their signals to the
 * components. A stage start opens the dock, so `runner` is given `openDock`;
 * the server has a single job slot shared by stage runs, weights downloads and
 * the self-update, so an adopted job has to be told apart before it is
 * followed.
 */
export default function App() {
  const config = createConfig();
  const layout = createLayout();
  const dataset = createDataset(config);
  const temp = createTemp(dataset);
  const stages = createStages(config);
  const runner = createRunner({
    config,
    stages,
    dataset,
    openDock: () => layout.setDockOpen(true),
  });
  const downloads = createDownloads(config);
  const updates = createUpdates(config);

  // Adopt a job the page did not start (already running on load, or started
  // from another tab). Keyed on `running`, not the ids: an id is kept after its
  // job ends, and a second externally-started job deserves adopting too.
  createEffect(
    on(config.info, (i) => {
      const id = i?.running;
      if (!id || runner.busy() || downloads.busy() || updates.busy()) return;
      // Only the id comes back on /api/info, so ask what it is before deciding
      // which follower gets it -- a download or an upgrade must not land in the
      // dock.
      void api
        .job(id)
        .then((j) => {
          if (j.kind === "download") downloads.adopt(j);
          else if (j.kind === "update") updates.adopt(j);
          else runner.attach(id);
        })
        .catch(() => runner.attach(id));
    }),
  );

  /** A dock button: open the panel on the stage it was last left on. Pressing
      the open panel's own button is a no-op; the dock folds by the ▾ in the
      strip's corner, so a mis-aimed second click cannot take the form out from
      under a run. */
  function pickPanel(panel: string, ss: Stage[]) {
    const want = stages.curPanel() === panel ? stages.curId() : stages.lastInPanel[panel];
    const s = ss.find((x) => x.id === want) ?? ss.find((x) => x.available) ?? ss[0];
    if (!s) return;
    batch(() => {
      stages.setCurId(s.id);
      layout.setDockOpen(true);
    });
  }

  return (
    <>
      <Header
        info={config.info()}
        list={dataset.list()}
        help={layout.allHelp()}
        onHelp={layout.toggleAllHelp}
        onGuide={() => layout.setGuideOpen(true)}
        downloading={downloads.busy()}
        missingModels={(config.models()?.models ?? []).filter((m) => !m.installed).length}
        updateReady={updates.ready()}
        onSettings={config.openSettings}
      />

      {/* The tree folds from its own bar and comes back on the rail it leaves
          behind. */}
      <Show when={!layout.sidebar()}>
        <button
          class="unfold"
          title={t().header.showSidebar}
          onClick={() => layout.setSidebar(true)}
        >
          <Icon name="chevronRight" />
        </button>
      </Show>

      <DatasetTree
        list={dataset.list()}
        loading={dataset.list.loading}
        error={dataset.list.error ? String(dataset.list.error) : undefined}
        mode={dataset.treeMode()}
        onMode={dataset.setTreeMode}
        groups={dataset.groups()}
        groupsLoading={dataset.groups.loading}
        groupsError={dataset.groups.error ? String(dataset.groups.error) : undefined}
        tree={dataset.tree()}
        grouped={dataset.grouped()}
        resetKey={`${dataset.treeMode()}|${dataset.debouncedQuery()}|${dataset.reload()}`}
        sel={dataset.sel()}
        onPick={dataset.pick}
        picked={dataset.pickedSet()}
        tempCount={temp.count()}
        upload={temp.upload()}
        tempError={temp.error()}
        onClearTemp={() => void temp.clear()}
        query={dataset.query()}
        onQuery={dataset.setQuery}
        onRefresh={dataset.refresh}
        pending={runner.pendingSet()}
        onCollapse={() => layout.setSidebar(false)}
      />

      {/* Two or more rows picked is compare view, in the item panel's place. */}
      <Show
        when={dataset.picked().length > 1}
        fallback={
          <ItemView
            item={dataset.item()}
            loading={dataset.item.loading}
            error={dataset.item.error ? String(dataset.item.error) : undefined}
            kind={dataset.sel()?.kind ?? "image"}
            canReveal={!!config.info()?.can_reveal}
            onSelectCaption={(kind) => dataset.setSel({ rel: dataset.sel()?.rel ?? "", kind })}
            proposal={runner.shownProposal()}
            proposalStage={stages.curTitle()}
            help={layout.helpOpen("caption")}
            onHelp={() => layout.toggleHelp("caption")}
            groups={layout.groupView()}
            onGroups={layout.toggleGroupView}
            onSaved={dataset.onSaved}
            analysis={dataset.analysis.error ? undefined : dataset.analysis()}
            onSetExcluded={dataset.setExcluded}
          />
        }
      >
        <CompareView
          rels={dataset.picked()}
          mode={layout.compareMode()}
          onMode={layout.setCompareMode}
          onOpen={(rel) => dataset.pick(rel, "image")}
          onClose={() => dataset.setPicked([])}
        />
      </Show>

      <Dock
        open={layout.dockOpen()}
        height={layout.dockH()}
        panels={stages.panels()}
        curPanel={stages.curPanel()}
        busy={runner.busy()}
        onPick={pickPanel}
        onToggle={layout.toggleDock}
        onResize={layout.grip}
      >
        <StagePanel
          cur={stages.cur()}
          siblings={stages.siblings()}
          onPick={(id) => {
            stages.setLastInPanel(stages.curPanel(), id);
            stages.setCurId(id);
          }}
          error={stages.all.error}
          values={stages.values()}
          setValue={stages.setValue}
          reset={stages.resetForm}
          busy={runner.busy()}
          locked={downloads.busy() || updates.busy()}
          rel={dataset.rel()}
          onRun={runner.run}
          onUndo={runner.undo}
          undoBlocked={runner.undoBlocked()}
          onCancel={runner.cancel}
          promote={dataset.space() === "temp" && stages.cur()?.id === "export"}
          onPromote={() => void temp.promote()}
          missingModels={stages.missingModels().map((m) => m.title)}
          onSettings={() => config.openSettings("models")}
          help={layout.helpOpen("stage")}
          onHelp={() => layout.toggleHelp("stage")}
        />
      </Dock>

      {/* Under the dock and the tree both: the window's own bottom edge, so a
          batch reports from wherever the page has been left. The download
          follower is not here -- it reports into the Settings dialog it was
          started from. */}
      <JobBar
        status={runner.status()}
        progress={runner.progress()}
        running={runner.busy()}
        hasLog={runner.log().length > 0}
        onLog={() => layout.setLogOpen(true)}
      />

      <JobLog
        open={layout.logOpen()}
        jobId={runner.jobId()}
        lines={runner.log()}
        status={runner.status()}
        progress={runner.progress()}
        running={runner.busy()}
        onCancel={runner.cancel}
        onClose={() => layout.setLogOpen(false)}
      />

      {/* The manual, over everything: it is read *about* the panel behind it,
          so it is a window of its own and not a pane of Settings. */}
      <DropZone on={temp.dragging()} />

      <Guidebook open={layout.guideOpen()} onClose={() => layout.setGuideOpen(false)} />

      {/* One card for every tag chip in the app; it floats, so it is mounted at
          the root. */}
      <TagLens onInstall={() => config.openSettings("models")} />

      {/* Four dialogs, not one with tabs: each entry point opens the one that
          fixes what it was pointing at, and OK writes only that one's blocks. */}
      <SettingsGeneral
        open={config.paneOpen("general")}
        info={config.info()}
        roots={config.roots()}
        helpOpen={layout.helpOpen}
        onHelp={layout.toggleHelp}
        onClose={config.closeSettings}
      />
      <SettingsAdvanced
        open={config.paneOpen("advanced")}
        roots={config.roots()}
        fields={stages.settingFields()}
        defaults={config.stageDefaults()}
        preprocess={stages.preprocessStage()}
        preprocessValues={config.settings.preprocess ?? {}}
        helpOpen={layout.helpOpen}
        onHelp={layout.toggleHelp}
        onClose={config.closeSettings}
      />
      <SettingsModels
        open={config.paneOpen("models")}
        info={config.info()}
        models={config.models()}
        busy={runner.busy() || downloads.busy()}
        downloading={downloads.busy()}
        downloadIds={downloads.ids()}
        progress={downloads.status()}
        helpOpen={layout.helpOpen}
        onHelp={layout.toggleHelp}
        onDownload={downloads.start}
        onCancelDownload={downloads.cancel}
        onClose={config.closeSettings}
      />
      <SettingsUpdate
        open={config.paneOpen("update")}
        info={updates.info()}
        checking={updates.checking()}
        busy={runner.busy() || downloads.busy() || updates.busy()}
        updating={updates.busy()}
        restart={updates.restart()}
        progress={updates.status()}
        log={updates.lines()}
        helpOpen={layout.helpOpen}
        onHelp={layout.toggleHelp}
        onCheck={updates.check}
        onAuto={updates.setAuto}
        onUpdate={() => updates.start(updates.info()?.latest)}
        onCancelUpdate={updates.cancel}
        onClose={config.closeSettings}
      />
    </>
  );
}
