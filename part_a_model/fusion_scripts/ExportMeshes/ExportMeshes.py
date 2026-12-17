"""
ExportMeshes.py  --  Fusion script (Python). Does NOT modify your design.
 
Exports ONE binary STL (millimetres) for every unique real part in the design
(screws, nuts, washers and heat-set inserts are skipped), plus manifest.csv
with each part's bounding box so we can sanity-check the export.
 
Each STL is written in the part's OWN coordinate frame (its local origin),
NOT in the robot's assembly position. The positions come from fusion_tree.csv.
 
CHECK: 'Trochanter_XSeries.stl' should have bounds
       x -31.5..5.51, y -15..15, z -30..30  (same as your manual export).
       If it does not, tell me before doing anything else.
 
UNTESTED: written from memory of the Fusion API. If it errors, send me the
error text.
"""
import adsk.core
import adsk.fusion
import traceback
import csv
import os
import re
 
CM_TO_MM = 10.0
SKIP = re.compile(r'screw|nut\b|washer|bolt|heat-set|insert|standoff|rivet', re.I)
 
 
def safe(fn, default=''):
    try:
        v = fn()
        return default if v is None else v
    except Exception:
        return default
 
 
def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if design is None:
            ui.messageBox('Open the Full Robot design first, then run this again.')
            return
 
        fd = ui.createFolderDialog()
        fd.title = 'Choose (or create) a folder for the STL files'
        if fd.showDialog() != adsk.core.DialogResults.DialogOK:
            return
        folder = fd.folder
 
        export_mgr = design.exportManager
        rows = []
        done = 0
        failed = []
 
        for comp in design.allComponents:
            name = comp.name
            if comp.bRepBodies.count == 0:      # pure assemblies have no geometry
                continue
            if SKIP.search(name):                # fasteners
                continue
 
            fname = re.sub(r'[^A-Za-z0-9_.-]+', '_', name) + '.stl'
            path = os.path.join(folder, fname)
            try:
                opts = export_mgr.createSTLExportOptions(comp, path)
                opts.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementMedium
                opts.isBinaryFormat = True
                opts.sendToPrintUtility = False
                export_mgr.execute(opts)
                done += 1
            except Exception:
                failed.append(name)
                continue
 
            bb = safe(lambda: comp.boundingBox, default=None)
            if bb is None:
                bbv = [''] * 6
            else:
                bbv = [round(v * CM_TO_MM, 3) for v in (
                    bb.minPoint.x, bb.minPoint.y, bb.minPoint.z,
                    bb.maxPoint.x, bb.maxPoint.y, bb.maxPoint.z)]
            pp = safe(lambda: comp.physicalProperties, default=None)
            # NOTE: mass depends on the material assigned in Fusion; imported
            # parts often have a default material, so treat mass as unreliable.
            mass_g = '' if pp is None else round(safe(lambda: pp.mass, 0) * 1000.0, 2)
            vol_mm3 = '' if pp is None else round(safe(lambda: pp.volume, 0) * 1000.0, 1)
            rows.append([name, fname, comp.bRepBodies.count] + bbv + [mass_g, vol_mm3])
 
        with open(os.path.join(folder, 'manifest.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['component', 'file', 'n_bodies',
                        'bbox_min_x_mm', 'bbox_min_y_mm', 'bbox_min_z_mm',
                        'bbox_max_x_mm', 'bbox_max_y_mm', 'bbox_max_z_mm',
                        'mass_g_UNRELIABLE', 'volume_mm3'])
            w.writerows(rows)
 
        msg = 'Exported %d STL files to:\n%s' % (done, folder)
        if failed:
            msg += '\n\nFAILED for: ' + ', '.join(failed)
        ui.messageBox(msg)
    except Exception:
        if ui:
            ui.messageBox('Failed:\n{}'.format(traceback.format_exc()))