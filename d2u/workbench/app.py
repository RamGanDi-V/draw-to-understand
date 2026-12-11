"""Draw-to-Understand research workbench (Gradio).

    python -m d2u.workbench                 # http://127.0.0.1:7860 on your PC
    python -m d2u.workbench --share         # public *.gradio.live link (use on Colab)

Tabs: 1 Studio (drawing difficulty) · 2 Diagnostics · 3 Runs · 4 Error gallery · 5 Compliance demo
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402

from ..qagen import qa
from . import compliance, evalrun, results, runs, studio

INTRO = """# Draw-to-Understand workbench
**Studio** makes drawings and rule-checked QA · **Diagnostics** compares models on the same items ·
**Runs** shows training logs · **Error gallery** labels wrong answers · **Compliance** checks rules on the Studio plan (oracle vs model)."""


def _studio_tab(sess):
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            gr.Markdown("### Source")
            source = gr.Radio(["synthetic", "ifc_duplex", "ifc_upload"], value="synthetic", label="Model source",
                              info="synthetic office floor / buildingSMART Duplex IFC / your own IFC")
            with gr.Row():
                seed = gr.Number(0, label="seed", precision=0)
                dice = gr.Button("🎲", scale=0, min_width=40)
            n_rooms = gr.Slider(4, 24, 12, step=1, label="rooms (synthetic)")
            n_plans = gr.Slider(1, 20, 1, step=1, label="plans in the QA batch (synthetic: seed, seed+1, ...)",
                                info="the sheet shows the first; the shortcut check needs 2+")
            ifc_file = gr.File(label="IFC file", file_types=[".ifc"], visible=False)
            storey = gr.Textbox("Level 1", label="storey (IFC)", visible=False)
            gr.Markdown("### Difficulty knobs")
            preset = gr.Radio(list(studio.PRESETS), value="medium", label="preset")
            ppm = gr.Slider(10, 100, 40, step=1, label="scale (px per m)")
            tpx = gr.Slider(4, 24, 11, step=0.5, label="annotation text (px)")
            dens = gr.Slider(0, 2, 1, step=0.5, label="density (symbols, clutter, grid)")
            lpx = gr.Slider(0.5, 3, 1.5, step=0.25, label="line width (px)")
            with gr.Row():
                sched = gr.Checkbox(True, label="door schedule")
                legend = gr.Checkbox(True, label="legend")
            gr.Markdown("### QA")
            per_t = gr.Slider(0, 20, 0, step=1, label="items per template (0 = all)")
            tmpl = gr.Dropdown(list(qa.TEMPLATES), multiselect=True, label="templates (empty = all)")
            bal = gr.Checkbox(False, label="balance answers (anti-shortcut)")
            go = gr.Button("Render + generate QA", variant="primary")
        with gr.Column(scale=3):
            info = gr.Markdown()
            with gr.Tabs():
                with gr.Tab("Sheet"):
                    img = gr.Image(type="pil", label="sheet (what the model sees)", height=620)
                with gr.Tab("SVG ground truth"):
                    svg = gr.HTML()
                    svg_src = gr.Code(language="html", label="SVG source", max_lines=20)
                with gr.Tab("Scale ladder"):
                    gr.Markdown("Same plan at shrinking scale and text size: where does a model stop reading it?")
                    ladder_btn = gr.Button("Render ladder (100% → 25%)")
                    ladder_gal = gr.Gallery(columns=4, height=420, object_fit="contain")
            gr.Markdown("### QA items · click a row to see its evidence")
            table = gr.Dataframe(headers=studio.ITEM_COLS, interactive=False, wrap=True, max_height=320,
                                 column_widths=["4%", "10%", "5%", "15%", "42%", "10%", "14%"])
            with gr.Row():
                ev_full = gr.Image(type="pil", label="evidence highlighted", height=360)
                ev_crop = gr.Image(type="pil", label="oracle crop", height=360)
            with gr.Accordion("Answer distribution per template (shortcut check)", open=False):
                dist = gr.Dataframe(interactive=False, wrap=True)
            gr.Markdown("### Counterfactual edit: change one fact, answers are recomputed")
            with gr.Row():
                edit = gr.Dropdown([], label="edit", scale=3)
                apply = gr.Button("Apply edit", scale=1)
            cf_info = gr.Markdown()
            with gr.Row():
                before = gr.Image(type="pil", label="before", height=380)
                after = gr.Image(type="pil", label="after", height=380)
            with gr.Row():
                diff = gr.Image(type="pil", label="difference (red = removed, blue = added)", height=380)
                diff_crop = gr.Image(type="pil", label="zoom on the change", height=380)
            cf_tab = gr.Dataframe(headers=["template", "question", "answer", "answer after edit"], interactive=False,
                                  wrap=True, max_height=260, column_widths=["18%", "52%", "15%", "15%"])
            gr.Markdown("### Export as an item set (Diagnostics can run models on it)")
            with gr.Row():
                name = gr.Textbox(label="item set name (optional)", scale=2)
                factors = gr.CheckboxGroup(["0.75", "0.50", "0.35", "0.25"], value=["0.50", "0.25"], scale=2,
                                           label="also render at scale (annotation-size ladder)")
                twins = gr.Checkbox(True, label="counterfactual twin per plan (cf condition)", scale=1)
                exp = gr.Button("Export PNG + SVG + QA (zip)", scale=1)
            zipf = gr.File(label="download")

    source.change(lambda s: (gr.update(visible=s == "ifc_upload"), gr.update(visible=s != "synthetic")),
                  source, [ifc_file, storey])
    preset.change(lambda p: [studio.PRESETS[p][k] for k in ("px_per_m", "text_px", "density", "line_px")],
                  preset, [ppm, tpx, dens, lpx])
    dice.click(studio.random_seed, None, seed)

    def run(s, source, seed, n_rooms, n_plans, ifc_file, storey, ppm, tpx, dens, lpx, sched, legend, per_t, tmpl, bal):
        try:
            plan = studio.load_plan(source, seed, n_rooms, dens, ifc_file, storey)
        except Exception as e:
            raise gr.Error(f"Could not load the model: {e}")
        st = studio.make_style(ppm, tpx, dens, lpx, sched, legend)
        s = studio.build(studio.Session(), plan, st, per_t, seed, tmpl, bal and n_plans <= 1)
        if source == "synthetic" and n_plans > 1:
            s = studio.add_batch(s, range(int(seed) + 1, int(seed) + int(n_plans)), n_rooms, per_t, tmpl, bal)
        svg_text = studio.sheet_svg(s.rendered)
        return (s, studio.stats(s), studio.sheet_image(s.rendered),
                f'<div style="max-height:620px;overflow:auto;background:#fff">{svg_text}</div>', svg_text,
                studio.items_table(s.items), studio.answer_dist(s.items),
                gr.update(choices=studio.edit_choices(plan), value=None), None, None, None, None, [], "")

    go.click(run, [sess, source, seed, n_rooms, n_plans, ifc_file, storey, ppm, tpx, dens, lpx, sched, legend, per_t, tmpl,
                   bal],
             [sess, info, img, svg, svg_src, table, dist, edit, ev_full, ev_crop, before, after, cf_tab, cf_info])

    def pick(s, evt: gr.SelectData):
        if not s.items:
            return None, None
        return studio.evidence_view(s, evt.index[0])

    table.select(pick, sess, [ev_full, ev_crop])

    def do_edit(s, choice):
        if not s.plan or not choice:
            raise gr.Error("Render a plan and pick an edit first.")
        s = studio.apply_edit(s, choice)
        rows = studio.cf_table(s.cf_rows)
        msg = f"**{s.cf_desc}** · {len(rows)} of {len(s.cf_rows)} answers change"
        d, dc = studio.cf_diff(s)
        return s, msg, studio.sheet_image(s.rendered), studio.sheet_image(s.rendered_cf), d, dc, rows

    apply.click(do_edit, [sess, edit], [sess, cf_info, before, after, diff, diff_crop, cf_tab])

    def do_ladder(s):
        if not s.plan:
            raise gr.Error("Render a plan first.")
        base = {k: v for k, v in s.style.__dict__.items() if k != "highlight"}
        p0, t0 = s.style.px_per_m, s.style.text_px
        return studio.ladder(s.plan, [(p0 * f, max(4, t0 * f)) for f in (1, 0.75, 0.5, 0.35, 0.25)], base)

    ladder_btn.click(do_ladder, sess, ladder_gal)

    def do_export(s, name, factors, twins):
        if not s.plan:
            raise gr.Error("Render a plan first.")
        z = studio.export(s, name or None, [1.0, *map(float, factors or [])], cf_twins=twins)
        gr.Info(f"Item set saved: {z[:-4]}  (pick it in Diagnostics → Run models)")
        return z

    exp.click(do_export, [sess, name, factors, twins], zipf)


def _diag_tab(rows_state):
    gr.Markdown("Accuracy by model × level × condition from result JSONL files (open models, frontier APIs, "
                "qagen probes). `cf_pair` = right on the original **and** the edited drawing.")
    with gr.Row():
        files = gr.Dropdown(results.find_files(), multiselect=True, value=results.find_files(), scale=4,
                            label="result files")
        refresh = gr.Button("↻", scale=0, min_width=40)
        up = gr.File(label="or upload .jsonl", file_types=[".jsonl"], file_count="multiple", scale=2)
    with gr.Row():
        models = gr.Dropdown([], multiselect=True, label="models (empty = all)")
        conds = gr.Dropdown([], multiselect=True, label="conditions (empty = all)")
        hm_cond = gr.Dropdown(["full"], value="full", label="heatmap condition")
        group = gr.Radio(["level", "template"], value="level", label="group rows by",
                         info="template = finer split for Studio sets (others keep their level)")
    load = gr.Button("Load", variant="primary")
    summ = gr.Markdown()
    piv = gr.Dataframe(interactive=False, wrap=True)
    hm = gr.Plot()
    with gr.Accordion("Rows (first 500 after filters)", open=False):
        allrows = gr.Dataframe(interactive=False, wrap=True, max_height=400)
    brk = gr.Plot(label="accuracy vs annotation size")
    with gr.Accordion("Run models on an item set", open=False):
        gr.Markdown("Item sets: your **Studio** exports (newest first) and the built-in ADA / Caltrans diagnostics "
                    "(Caltrans downloads its PDF once). `baseline:majority` is free and needs no model. "
                    "`hf:` loads a local model (GPU recommended). `openrouter:` is paid and stops at the budget. "
                    "Results go to `work/workbench/results/` and resume where they stopped.")
        with gr.Row():
            sets0 = evalrun.item_sets()
            iset = gr.Dropdown(sets0, value=sets0[0] if sets0 else None, label="item set", scale=4,
                               info="newest first")
            iref = gr.Button("↻", scale=0, min_width=40)
        with gr.Row():
            spec = gr.Dropdown(["baseline:majority"] + evalrun.HF_DEFAULTS + evalrun.OR_DEFAULTS,
                               value="baseline:majority", allow_custom_value=True, label="model", scale=3)
            key = gr.Textbox(type="password", label="OpenRouter key (or env OPENROUTER_API_KEY)", scale=2)
            budget = gr.Number(5.0, label="budget cap (USD)", scale=1)
        with gr.Row():
            c0 = evalrun.conditions(sets0[0]) if sets0 else []
            rconds = gr.CheckboxGroup(c0, value=c0, label="conditions", scale=4)
            limit = gr.Number(0, label="first N items (0 = all)", precision=0, scale=1)
        with gr.Row():
            go = gr.Button("Run", variant="primary")
            stop = gr.Button("Stop")
        prog = gr.Markdown()

    def set_conds(p):
        if not p:
            return gr.update(choices=[], value=[])
        cs = evalrun.conditions(p)
        return gr.update(choices=cs, value=[c for c in cs if c not in ("hires", "ocr", "m3", "m4")])

    def refresh_sets():
        ss = evalrun.item_sets()
        return gr.update(choices=ss, value=ss[0] if ss else None), set_conds(ss[0] if ss else None)

    iref.click(refresh_sets, None, [iset, rconds])
    iset.change(set_conds, iset, rconds)

    def do_run(p, spec, key, budget, conds, limit, cur_files):
        if not p or not conds:
            raise gr.Error("Pick an item set and at least one condition.")
        try:
            iset_obj = evalrun.open_set(p)
            r = evalrun.make_runner(spec, iset_obj, key or None, budget)
        except Exception as e:
            raise gr.Error(str(e))
        ok = n = 0
        t0 = last = time.time()
        for k, tot, row in evalrun.run(iset_obj, r, conds, limit):
            if row:
                n += 1; ok += row["ok"]
                if time.time() - last < 0.5:
                    continue
                last = time.time()
                cost = f" · ${r.spent:.2f}" if hasattr(r, "spent") else ""
                yield (f"**{r.name}** {k}/{tot} · acc so far {ok / n:.2f}{cost} · {time.time() - t0:.0f}s\n\n"
                       f"`{row['cond']}` `{row['id']}` → `{row['pred'][:60]}` (gold `{row['gold']}`)"), gr.update()
        out = evalrun.out_path(iset_obj.name, r.name)
        yield (f"**done** · {n} new answers · acc {ok / max(n, 1):.2f} · `{out}` (added to the result files above)",
               gr.update(choices=results.find_files(), value=list(dict.fromkeys([*(cur_files or []), out]))))

    refresh.click(lambda: gr.update(choices=results.find_files()), None, files)

    def do_load(files, up, models, conds, hmc, group):
        paths = list(files or []) + [f if isinstance(f, str) else f.name for f in (up or [])]
        rows = results.load(paths)
        df = results.frame(rows, models, conds)
        if group == "template" and not df.empty:
            t = df.template.fillna("")
            df = df.assign(level=df.level.where(t == "", df.dataset + ":" + t))
        if df.empty:
            raise gr.Error("No rows. Pick at least one result file.")
        all_df = results.frame(rows)
        cond_list = sorted(all_df.cond.unique())
        hmc = hmc if hmc in cond_list else ("full" if "full" in cond_list else cond_list[0])
        md = (f"{len(df)} answers · {df.model.nunique()} models · {df.id.nunique()} items · "
              f"overall accuracy {df.ok.mean():.2f}")
        warn = results.bias_warnings(all_df)
        if warn:
            md += ("\n\n⚠️ **Answer bias**: these levels can be answered without reading the drawing "
                   "(balance their answers before trusting them): " + " · ".join(warn))
        elif "baseline-majority" not in set(all_df.model):
            md += "\n\nTip: run `baseline:majority` on the same item set to see which levels are guessable."
        return (rows, md, results.pivot(df), results.heatmap(df, hmc), results.breakdown(df),
                df.drop(columns=["source"]).head(500),
                gr.update(choices=sorted(all_df.model.unique())), gr.update(choices=cond_list),
                gr.update(choices=cond_list, value=hmc))

    load_outs = [rows_state, summ, piv, hm, brk, allrows, models, conds, hm_cond]
    load.click(do_load, [files, up, models, conds, hm_cond, group], load_outs)
    ev = go.click(do_run, [iset, spec, key, budget, rconds, limit, files], [prog, files]).then(
        do_load, [files, up, models, conds, hm_cond, group], load_outs)
    stop.click(None, None, None, cancels=[ev])


def _runs_tab():
    gr.Markdown("Training runs written by `d2u.logger.RunLogger` (`metrics.jsonl`, `samples/`, `REPORT.md`). "
                "On Colab, mount Drive and add `/content/drive/MyDrive/draw-to-understand`.")
    with gr.Row():
        roots = gr.Textbox(", ".join(runs.RUN_ROOTS), label="folders to scan (comma separated)", scale=4)
        scan = gr.Button("Scan", scale=1)
    with gr.Row():
        sel = gr.Dropdown([], multiselect=True, label="runs (overlay)", scale=3)
        keys = gr.Dropdown([], multiselect=True, label="metrics", scale=3)
    plot = gr.Plot()
    with gr.Row():
        with gr.Column():
            rep = gr.Markdown()
        with gr.Column():
            cfg = gr.Code(language="json", label="config.json of the first selected run", max_lines=25)
    gr.Markdown("### Rollout samples (model SVG vs. ground truth)")
    step = gr.Dropdown([], label="step")
    gal = gr.Gallery(columns=4, height=420, object_fit="contain")
    stext = gr.Markdown()
    with gr.Accordion("Launch a run (next step)", open=False):
        gr.Markdown("Planned: pick EXPERIMENT / TRAIN_MODE, send it to Colab or the GPU server, and follow it here. "
                    "For now start `notebooks/00_run_all.ipynb` and point this tab at its run folder.")

    def do_scan(roots):
        found = runs.find_runs([r.strip() for r in roots.split(",") if r.strip()])
        if not found:
            gr.Warning("No run folders with metrics.jsonl found.")
        return gr.update(choices=found, value=found[:1])

    scan.click(do_scan, roots, sel)

    def do_sel(sel):
        if not sel:
            return gr.update(choices=[]), None, "", "", gr.update(choices=[])
        ks = runs.metric_keys(sel[0])
        default = [k for k in ks if "reward" in k or k.startswith("val/")][:3] or ks[:2]
        return (gr.update(choices=ks, value=default), runs.plot(sel, default), runs.text_file(sel[0], "REPORT.md"),
                runs.text_file(sel[0], "config.json"),
                gr.update(choices=runs.sample_steps(sel[0]), value=(runs.sample_steps(sel[0]) or [None])[-1]))

    sel.change(do_sel, sel, [keys, plot, rep, cfg, step])
    keys.change(lambda s, k: runs.plot(s or [], k), [sel, keys], plot)
    step.change(lambda s, st: (runs.sample_images(s[0], st), runs.sample_text(s[0], st)) if s and st else ([], ""),
                [sel, step], [gal, stext])


def _gallery_tab(rows_state):
    gr.Markdown("Wrong answers from the rows loaded in **Diagnostics**. Pick one, look at what the model saw, "
                f"and tag the error type. Labels go to `{results.LABELS}`.")
    with gr.Row():
        only_full = gr.Checkbox(True, label="image conditions only")
        refresh = gr.Button("Show wrong answers")
    wrong = gr.Dataframe(headers=["#", "model", "id", "cond", "level", "pred", "gold", "label"], interactive=False,
                         wrap=True, max_height=300,
                         column_widths=["4%", "15%", "16%", "6%", "11%", "22%", "11%", "15%"])
    cur = gr.State(None)
    with gr.Row():
        with gr.Column(scale=3):
            pic = gr.Image(type="pil", label="what the model saw", height=560)
            ref = gr.Image(type="pil", label="reference (original sheet for cf, oracle crop for full@)", height=360)
        with gr.Column(scale=2):
            qtext = gr.Markdown()
            lab = gr.Radio(results.ERROR_TYPES, label="error type")
            note = gr.Textbox(label="note", lines=2)
            save = gr.Button("Save label", variant="primary")
            saved = gr.Markdown()
    sub = gr.State([])

    def show(rows, only_full):
        L = results.labels()
        rs = [r for r in rows if not r["ok"] and (r["cond"] != "text" or not only_full)]
        tab = [[i, r["model"], r["id"], r["cond"], r["level"], r["pred"][:120], r["gold"],
                L.get((r["model"], r["id"], r["cond"]), {}).get("label", "")] for i, r in enumerate(rs)]
        if not rs:
            gr.Warning("No wrong answers loaded. Load result files in Diagnostics first.")
        return rs, tab

    refresh.click(show, [rows_state, only_full], [sub, wrong])

    def pick(rs, evt: gr.SelectData):
        r = rs[evt.index[0]]
        im, q = results.item_image(r)
        prev = results.labels().get((r["model"], r["id"], r["cond"]), {})
        rim, rcap = results.item_compare(r)
        md = (f"**{r['model']}** · `{r['id']}` · {r['cond']} · {r['level']}\n\n**Q:** {q}\n\n"
              f"**pred:** {r['pred']}\n\n**gold:** {r['gold']}" + (f"\n\n_reference: {rcap}_" if rcap else ""))
        return r, im, rim, md, prev.get("label"), prev.get("note", "")

    wrong.select(pick, sub, [cur, pic, ref, qtext, lab, note])

    def do_save(r, lab, note):
        if not r or not lab:
            raise gr.Error("Pick a row and an error type.")
        results.save_label(r, lab, note)
        return f"saved: {r['id']} → {lab}"

    save.click(do_save, [cur, lab, note], saved)


def _compliance_tab(sess):
    gr.Markdown("Rule check on the plan rendered in **Studio**. The oracle computes each verdict from the model "
                "behind the drawing and marks violations in red; **Ask a model** poses the same rules as questions "
                "on the sheet image and compares. End goal: a small local model that matches the oracle.")
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            door_min = gr.Slider(700, 1000, 850, step=5, label="door clear width ≥ (mm)")
            corr_min = gr.Slider(900, 2000, 1200, step=10, label="corridor clear width ≥ (mm)")
            max_doors = gr.Slider(1, 5, 2, step=1, label="doors to pass to reach outside ≤")
            win = gr.Checkbox(True, label="habitable rooms need a window")
            show_ok = gr.Checkbox(False, label="also mark passing elements (green)")
            chk = gr.Button("Check plan (oracle)", variant="primary")
            gr.Markdown("### Ask a model")
            spec = gr.Dropdown(evalrun.HF_DEFAULTS + evalrun.OR_DEFAULTS, value=evalrun.HF_DEFAULTS[0],
                               allow_custom_value=True, label="model")
            key = gr.Textbox(type="password", label="OpenRouter key (if openrouter:)")
            budget = gr.Number(2.0, label="budget cap (USD)")
            ask = gr.Button("Ask model the same rules")
        with gr.Column(scale=3):
            summ = gr.Markdown()
            img = gr.Image(type="pil", label="violations marked", height=620)
            tab = gr.Dataframe(headers=["rule", "element", "where", "value", "required", "verdict"],
                               interactive=False, wrap=True, max_height=360,
                               column_widths=["22%", "9%", "33%", "13%", "13%", "10%"])
            cmp_md = gr.Markdown()
            cmp = gr.Dataframe(headers=["question", "oracle", "model", "agree"], interactive=False, wrap=True,
                               max_height=360, column_widths=["60%", "13%", "17%", "10%"])

    def do_check(s, dm, cm, md, w, so):
        if not s.plan:
            raise gr.Error("Render a plan in Studio first.")
        rows = compliance.check(s.plan, dm, cm, md, w)
        t = [[r["rule"], r["element"], r["where"], r["value"], r["required"], "pass" if r["ok"] else "FAIL"]
             for r in sorted(rows, key=lambda r: r["ok"])]
        return compliance.summary(rows), compliance.marked_sheet(s.plan, s.style, rows, so), t

    chk.click(do_check, [sess, door_min, corr_min, max_doors, win, show_ok], [summ, img, tab])

    def do_ask(s, dm, cm, md, w, spec, key, budget):
        if not s.plan:
            raise gr.Error("Render a plan in Studio first.")
        items = compliance.questions(s.plan, dm, cm, md, w)
        try:
            r = evalrun.make_runner(spec, None, key or None, budget)
        except Exception as e:
            raise gr.Error(str(e))
        image = studio.sheet_image(s.rendered)
        out, agree = [], 0
        for k, it in enumerate(items):
            pred = r(it, image, it["prompt"], evalrun.PLAN_SYS)
            ok = qa.score(it, pred) > 0
            agree += ok
            out.append([it["question"], it["answer"], pred[:80], "✓" if ok else "✗"])
            yield f"{r.name}: {k + 1}/{len(items)} · agreement {agree / (k + 1):.2f}", out
        yield f"**{r.name}** agrees with the oracle on {agree} of {len(items)} rule questions", out

    ask.click(do_ask, [sess, door_min, corr_min, max_doors, win, spec, key, budget], [cmp_md, cmp])


def build():
    with gr.Blocks(title="D2U workbench") as demo:
        gr.Markdown(INTRO)
        rows_state = gr.State([])
        sess = gr.State(studio.Session())
        with gr.Tab("1 · Studio"):
            _studio_tab(sess)
        with gr.Tab("2 · Diagnostics"):
            _diag_tab(rows_state)
        with gr.Tab("3 · Runs"):
            _runs_tab()
        with gr.Tab("4 · Error gallery"):
            _gallery_tab(rows_state)
        with gr.Tab("5 · Compliance"):
            _compliance_tab(sess)
    return demo


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public gradio.live link (Colab)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("D2U_PORT", 7860)))
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    build().launch(share=a.share, server_name=a.host, server_port=a.port, inbrowser=not a.share)
