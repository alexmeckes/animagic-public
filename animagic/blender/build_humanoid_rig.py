"""Bind an unchanged surface to an explicitly declared anatomical skeleton.

Bone-heat binding runs on a welded temporary proxy; original faces/UVs survive.
Landmarks are supplied by a profile, not inferred or certified by this script.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy,bmesh
from mathutils import Matrix
from mathutils.kdtree import KDTree
from _common import reset_scene,import_glb,mesh_objects,export_glb,make_parser,script_args,emit,fail
p=make_parser('Build declared humanoid rig');p.add_argument('--input',required=True);p.add_argument('--profile',required=True);p.add_argument('--out',required=True);p.add_argument('--blend',required=True);p.add_argument('--fill-unweighted-distance',type=float,default=0.);a=p.parse_args(script_args())
profile=json.loads(Path(a.profile).read_text());reset_scene();objs=import_glb(a.input);meshes=mesh_objects(objs)
# Store surface in world-space, with the old neutral armature removed.
for o in meshes:
    world=o.matrix_world.copy();o.parent=None;o.matrix_world=world
    for m in list(o.modifiers):
        if m.type=='ARMATURE':o.modifiers.remove(m)
    o.data.transform(o.matrix_world);o.matrix_world=Matrix.Identity(4)
    for g in list(o.vertex_groups):o.vertex_groups.remove(g)
for o in list(bpy.data.objects):
    if o.type=='ARMATURE':bpy.data.objects.remove(o,do_unlink=True)
arm=bpy.data.objects.new('Deckhand_Humanoid',bpy.data.armatures.new('Deckhand_Humanoid'));bpy.context.collection.objects.link(arm)
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True);bpy.context.view_layer.objects.active=arm;bpy.ops.object.mode_set(mode='EDIT')
for spec in profile['bones']:
    b=arm.data.edit_bones.new(spec['name']);b.head=spec['head'];b.tail=spec['tail'];b.use_deform=spec.get('deform',True)
    if spec.get('parent'):b.parent=arm.data.edit_bones[spec['parent']]
bpy.ops.object.mode_set(mode='OBJECT');reports=[]
for o in meshes:
    proxy=o.copy();proxy.data=o.data.copy();bpy.context.collection.objects.link(proxy);proxy.name='BindingProxy'
    bm=bmesh.new();bm.from_mesh(proxy.data);bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-6);bm.to_mesh(proxy.data);bm.free()
    bpy.ops.object.select_all(action='DESELECT');proxy.select_set(True);arm.select_set(True);bpy.context.view_layer.objects.active=arm
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    tree=KDTree(len(proxy.data.vertices))
    for v in proxy.data.vertices:tree.insert(v.co,v.index)
    tree.balance();names={g.index:g.name for g in proxy.vertex_groups};groups={n:o.vertex_groups.new(name=n) for n in names.values()};unweighted=0;worst_distance=0;filled=[]
    weighted=[v for v in proxy.data.vertices if any(g.weight>1e-8 for g in v.groups)]
    weighted_tree=KDTree(len(weighted))
    for v in weighted:weighted_tree.insert(v.co,v.index)
    weighted_tree.balance()
    for v in o.data.vertices:
        _,index,d=tree.find(v.co);worst_distance=max(worst_distance,d)
        entries=sorted([(names[g.group],g.weight) for g in proxy.data.vertices[index].groups if g.weight>1e-8],key=lambda p:-p[1])[:4]
        total=sum(w for n,w in entries)
        if total<1e-8:
            _,donor,distance=weighted_tree.find(v.co)
            if a.fill_unweighted_distance<=0 or distance>a.fill_unweighted_distance:
                unweighted+=1;continue
            entries=sorted([(names[g.group],g.weight) for g in proxy.data.vertices[donor].groups if g.weight>1e-8],key=lambda p:-p[1])[:4]
            total=sum(w for n,w in entries);filled.append({'vertex':v.index,'position':list(v.co),'distance':distance,'donor_bones':[n for n,w in entries]})
        for n,w in entries:groups[n].add([v.index],w/total,'REPLACE')
    if unweighted:fail(f'Bone heat left {unweighted} unweighted vertices; no silent fallback')
    if worst_distance>1e-5:fail('Proxy surface correspondence failed')
    mod=o.modifiers.new('Humanoid Skin','ARMATURE');mod.object=arm;o.parent=arm
    reports.append({'object':o.name,'original_vertices':len(o.data.vertices),'proxy_vertices':len(proxy.data.vertices),'unweighted':unweighted,'max_transfer_distance':worst_distance,'unweighted_island_fills':filled,'fill_distance_limit':a.fill_unweighted_distance})
    bpy.data.objects.remove(proxy,do_unlink=True)
arm.show_in_front=True
Path(a.out).parent.mkdir(parents=True,exist_ok=True);export_glb(a.out,animations=False);bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.blend).resolve()))
report={'ok':True,'out':a.out,'blend':a.blend,'binding':'Blender bone heat on welded proxy; nearest-position transfer; top four weights normalized','landmarks':'Declared profile; anatomical and deformation qualification still required','meshes':reports,'bones':len(profile['bones'])}
Path(a.out).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');emit(report)
