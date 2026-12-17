"""
DumpTree.py  --  Fusion script (Python). READ-ONLY: it does not change your design.
 
Writes two CSV files next to each other:
  <name>.csv         one row per part/sub-assembly in the whole Full Robot tree,
                     with its position (mm) and rotation in the robot
  <name>_joints.csv  one row per joint / as-built joint Fusion knows about
 
NOTE: Fusion's API works internally in centimetres. This script converts
lengths to millimetres so they match the STL files and the dissertation.
 
UNTESTED: written from memory of the Fusion API. If it errors, copy the error
message and send it back.
"""
import adsk.core
import adsk.fusion
import traceback
import csv
 
CM_TO_MM = 10.0
 
JOINT_TYPES = {0: 'rigid', 1: 'revolute', 2: 'slider', 3: 'cylindrical',
               4: 'pin_slot', 5: 'planar', 6: 'ball'}
 
 
def safe(fn, default=''):
    """Run fn(); if anything fails (missing property etc.) return default."""
    try:
        v = fn()
        return default if v is None else v
    except Exception:
        return default
 
 
def write_tree(root, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['depth', 'path', 'component', 'n_child_occurrences',
                    'n_bodies', 'grounded',
                    'x_mm', 'y_mm', 'z_mm',
                    'r00', 'r01', 'r02', 'r10', 'r11', 'r12', 'r20', 'r21', 'r22'])
        n = 0
        for occ in root.allOccurrences:
            comp = occ.component
            m = occ.transform2  # pose of this occurrence in the robot (root) frame
            row = [
                occ.fullPathName.count('+') + 1,
                occ.fullPathName,
                comp.name,
                comp.occurrences.count,
                comp.bRepBodies.count,
                safe(lambda: occ.isGrounded),
                round(m.getCell(0, 3) * CM_TO_MM, 3),
                round(m.getCell(1, 3) * CM_TO_MM, 3),
                round(m.getCell(2, 3) * CM_TO_MM, 3),
            ]
            for r in range(3):
                for c in range(3):
                    row.append(round(m.getCell(r, c), 6))
            w.writerow(row)
            n += 1
    return n
 
 
def collect_joints(design):
    seen = {}
    for comp in design.allComponents:
        for kind, coll in (('joint', comp.joints), ('as_built', comp.asBuiltJoints)):
            for j in coll:
                key = safe(lambda: j.entityToken, default=id(j))
                if key not in seen:
                    seen[key] = (kind, comp.name, j)
    return list(seen.values())
 
 
def write_joints(design, path):
    items = collect_joints(design)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kind', 'owner_component', 'name', 'type',
                    'occurrence_one', 'occurrence_two',
                    'origin_x_mm', 'origin_y_mm', 'origin_z_mm',
                    'axis_x', 'axis_y', 'axis_z',
                    'limit_min_deg', 'limit_max_deg'])
        for kind, owner, j in items:
            jm = j.jointMotion
            jtype = JOINT_TYPES.get(safe(lambda: jm.jointType, default=-1), 'other')
            occ1 = safe(lambda: j.occurrenceOne.fullPathName)
            occ2 = safe(lambda: j.occurrenceTwo.fullPathName)
 
            def origin():
                g = j.geometryOrOriginOne
                g = getattr(g, 'geometry', g)
                return g.origin
            p = safe(origin, default=None)
            ox, oy, oz = ('', '', '') if p is None else (
                round(p.x * CM_TO_MM, 3), round(p.y * CM_TO_MM, 3), round(p.z * CM_TO_MM, 3))
 
            axis = safe(lambda: jm.rotationAxisVector, default=None)
            ax, ay, az = ('', '', '') if axis is None else (
                round(axis.x, 4), round(axis.y, 4), round(axis.z, 4))
 
            def lim(which):
                lims = jm.rotationLimits
                if which == 'min' and lims.isMinimumValueEnabled:
                    return round(lims.minimumValue * 57.29578, 2)
                if which == 'max' and lims.isMaximumValueEnabled:
                    return round(lims.maximumValue * 57.29578, 2)
                return ''
            w.writerow([kind, owner, j.name, jtype, occ1, occ2,
                        ox, oy, oz, ax, ay, az,
                        safe(lambda: lim('min')), safe(lambda: lim('max'))])
    return len(items)
 
 
def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if design is None:
            ui.messageBox('Open the Full Robot design first, then run this again.')
            return
 
        dlg = ui.createFileDialog()
        dlg.title = 'Choose where to save the tree CSV'
        dlg.filter = 'CSV files (*.csv)'
        dlg.initialFilename = 'fusion_tree.csv'
        if dlg.showSave() != adsk.core.DialogResults.DialogOK:
            return
        path = dlg.filename
        if not path.lower().endswith('.csv'):
            path += '.csv'
        joints_path = path[:-4] + '_joints.csv'
 
        n_occ = write_tree(design.rootComponent, path)
        n_j = write_joints(design, joints_path)
        ui.messageBox('Done.\n%d parts/assemblies -> %s\n%d joints -> %s'
                      % (n_occ, path, n_j, joints_path))
    except Exception:
        if ui:
            ui.messageBox('Failed:\n{}'.format(traceback.format_exc()))