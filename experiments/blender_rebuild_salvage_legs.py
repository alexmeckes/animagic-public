"""Rebuild short trouser legs with authored rings on the authoring rig copy."""
import sys,math,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'animagic/blender'))
import bpy,bmesh
from mathutils import Vector
from _common import reset_scene,import_glb,export_glb,single_armature,mesh_objects,make_parser,script_args
p=make_parser('Rebuild short legs');p.add_argument('--input',required=True);p.add_argument('--out',required=True);p.add_argument('--blend',required=True);a=p.parse_args(script_args())
reset_scene();objs=import_glb(a.input);arm=single_armature();original=mesh_objects(objs)[0]
pants=bpy.data.materials.new('Authored trouser fabric');pants.diffuse_color=(.27,.063,.027,1);pants.use_nodes=True
pants.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=pants.diffuse_color
pants.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value=.85


def piece(name,cuts):
    obj=original.copy();obj.data=original.data.copy();bpy.context.collection.objects.link(obj);obj.name=name
    bm=bmesh.new();bm.from_mesh(obj.data)
    # glTF carries duplicated seam vertices. Weld physical positions while UVs
    # remain on face corners; otherwise hole filling would cap every UV island.
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-6)
    for point,normal,inner,outer in cuts:
        bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),plane_co=point,plane_no=normal,
                              clear_inner=inner,clear_outer=outer,dist=1e-6)
    obj.data.materials.append(pants)
    cut_edges=[e for e in bm.edges if e.is_boundary and any(
        all(abs((v.co-Vector(point)).dot(Vector(normal)))<1e-5 for v in e.verts) for point,normal,_,_ in cuts)]
    fill=bmesh.ops.holes_fill(bm,edges=cut_edges,sides=0)
    for f in fill['faces']:f.material_index=len(obj.data.materials)-1
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(obj.data);bm.free();obj.data.update()
    for poly in obj.data.polygons:poly.use_smooth=True
    return obj


body=piece('CrewBody',[((0,0,.235),(0,0,1),True,False)])
leg_names=[b.name for b in arm.data.bones if any(b.name.startswith(s+'_'+n) for s in 'LR' for n in ['Thigh','Calf','Foot','Toe'])]
leg_groups={g.index for g in body.vertex_groups if g.name in leg_names}
waist=body.vertex_groups.get('Waist')
for v in body.data.vertices:
    total=sum(g.weight for g in v.groups if g.group in leg_groups)
    if total:waist.add([v.index],total,'ADD')
for name in leg_names:
    g=body.vertex_groups.get(name)
    if g:body.vertex_groups.remove(g)
for side,sign in [('L',1),('R',-1)]:
    boot=piece(side+'_Boot',[((0,0,.105),(0,0,1),False,True),((0,0,0),(1,0,0),sign==1,sign==-1)])
    for g in list(boot.vertex_groups):boot.vertex_groups.remove(g)
    group=boot.vertex_groups.new(name=side+'_Foot');group.add(list(range(len(boot.data.vertices))),1.,'REPLACE')
    rings=[(.265,.076,.08),(.245,.073,.077),(.225,.067,.071),(.212,.063,.067),(.202,.061,.064),(.19,.057,.061),(.165,.053,.056),(.14,.05,.051),(.12,.048,.047),(.103,.047,.044)]
    vertices=[];faces=[];count=12
    for z,rx,ry in rings:
        for i in range(count):
            angle=2*math.pi*i/count;vertices.append((sign*.108+rx*math.cos(angle),.007+ry*math.sin(angle),z))
    for j in range(len(rings)-1):
        for i in range(count):faces.append((j*count+i,j*count+(i+1)%count,(j+1)*count+(i+1)%count,(j+1)*count+i))
    faces+=[tuple(reversed(range(count))),tuple((len(rings)-1)*count+i for i in range(count))]
    mesh=bpy.data.meshes.new(side+'_TrouserLegMesh');mesh.from_pydata(vertices,[],faces);mesh.materials.append(pants);mesh.update()
    for poly in mesh.polygons:poly.use_smooth=True
    obj=bpy.data.objects.new(side+'_TrouserLeg',mesh);bpy.context.collection.objects.link(obj)
    mod=obj.modifiers.new('Authored leg deformation','ARMATURE');mod.object=arm
    groups={n:obj.vertex_groups.new(name=side+'_'+n) for n in ['Thigh','Calf','Foot']}
    for i,v in enumerate(mesh.vertices):
        z=v.co.z
        thigh=max(0,min(1,(z-.145)/(.265-.145)))
        thigh=thigh*thigh*(3-2*thigh)
        # Trouser cuffs follow the shin and overlap the independently rigid boot.
        # They do not stretch between the shin and the rotating sole.
        foot=0.
        values={'Thigh':thigh,'Calf':(1-thigh)*(1-foot),'Foot':(1-thigh)*foot}
        for n,w in values.items():
            if w:groups[n].add([i],w,'REPLACE')
    bm=bmesh.new();bm.from_mesh(mesh);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(mesh);bm.free()
    # Dedicated UVs for the new fabric surface; the original body/boot UVs remain.
    uv=mesh.uv_layers.new(name='UVMap')
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi=mesh.loops[li].vertex_index;uv.data[li].uv=((vi%count)/count,(vi//count)/(len(rings)-1))
    obj['construction']='Ten tapered twelve-vertex rings, with weights around knee and ankle; capped ends overlap inside clothing/boots.'
bpy.data.objects.remove(original,do_unlink=True)
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
export_glb(a.out,animations=False)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.blend).resolve()))
Path(a.out).with_suffix('.json').write_text(json.dumps({'scope':'Lower trouser region rebuilt; retained body and source boots with capped cuts.',
    'body_cut_z':.235,'boot_cut_z':.105,'new_leg_rings':10,'ring_vertices':12,'new_material':'Authored trouser fabric',
    'joint_pivots':'Authored rig knee z=.205 / ankle z=.095','topology':'Separate capped body, trousers and boots; overlaps are intentional garment assembly.'},indent=2)+'\n')
