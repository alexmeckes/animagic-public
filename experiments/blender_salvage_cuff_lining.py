"""Extrude the two inspected open trouser hems into hidden inner cuff overlaps."""
import json
from pathlib import Path
import sys
import argparse
import bpy
from mathutils import Vector


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:]);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(Path(args.input).resolve()))
    obj=next(o for o in bpy.context.scene.objects if o.type=='MESH');mesh=obj.data
    verts=[v.co.copy() for v in mesh.vertices];faces=[list(p.vertices) for p in mesh.polygons]
    old_count=len(verts);old_faces=len(faces)
    world=[obj.matrix_world@v for v in verts]
    # Only UV copies of the same position are welded for boundary discovery;
    # no original geometry or skin vertices are actually merged.
    groups={};inv=[];representatives=[]
    for i,v in enumerate(world):
        key=tuple(round(float(x),6) for x in v)
        if key not in groups:groups[key]=len(groups);representatives.append(i)
        inv.append(groups[key])
    edges={}
    for face in faces:
        for a,b in zip(face,face[1:]+face[:1]):
            key=tuple(sorted((inv[a],inv[b])));edges.setdefault(key,[]).append((a,b))
    boundary=[items[0] for items in edges.values() if len(items)==1 and
              all(.075<world[i].z<.082 for i in items[0])]
    if len(boundary)!=30:raise ValueError(f'Expected two inspected 15-edge hem rings, found {len(boundary)}')
    weights=[[(g.group,g.weight) for g in v.groups] for v in mesh.vertices]
    group_names=[g.name for g in obj.vertex_groups]
    uv={layer.name:[tuple(x.uv) for x in layer.data] for layer in mesh.uv_layers}
    normals=[tuple(n.vector) for n in mesh.corner_normals]
    materials=list(mesh.materials);material_indices=[p.material_index for p in mesh.polygons]
    smooth=[p.use_smooth for p in mesh.polygons]
    if mesh.color_attributes:raise ValueError('Color attributes need explicit preservation before lining rebuild')
    lining=bpy.data.materials.new('CuffInterior');lining.diffuse_color=(.035,.035,.035,1);lining.use_nodes=True
    bsdf=lining.node_tree.nodes.get('Principled BSDF');bsdf.inputs['Base Color'].default_value=(.035,.035,.035,1);bsdf.inputs['Roughness'].default_value=.9
    materials.append(lining);new_index={}
    for side in [-1,1]:
        ids=sorted({i for edge in boundary for i in edge if side*world[i].x>0})
        unique=sorted({inv[i] for i in ids});center=sum((world[representatives[i]] for i in unique),Vector())/len(unique)
        for i in ids:
            g=inv[i]
            if g not in new_index:
                point=world[i].copy();point.x=center.x+.80*(point.x-center.x);point.y=center.y+.80*(point.y-center.y);point.z-=.025
                new_index[g]=len(verts);verts.append(obj.matrix_world.inverted()@point);weights.append(weights[i].copy())
    for a,b in boundary:
        # Reverse the old boundary edge to continue its oriented surface.
        faces.append([b,a,new_index[inv[a]],new_index[inv[b]]])
    replacement=bpy.data.meshes.new(mesh.name+'_CuffLining');replacement.from_pydata(verts,[],faces);replacement.update()
    for mat in materials:replacement.materials.append(mat)
    for i,p in enumerate(replacement.polygons):
        p.material_index=material_indices[i] if i<old_faces else len(materials)-1
        p.use_smooth=smooth[i] if i<old_faces else True
    for name,data in uv.items():
        layer=replacement.uv_layers.new(name=name)
        for i,value in enumerate(data):layer.data[i].uv=value
        for p in list(replacement.polygons)[old_faces:]:
            for loop,coord in zip(p.loop_indices,[(0,0),(1,0),(1,1),(0,1)]):layer.data[loop].uv=coord
    normals.extend([(0.,0.,0.)]*(len(replacement.loops)-len(normals)))
    replacement.normals_split_custom_set(normals)
    obj.data=replacement
    obj.vertex_groups.clear()
    for name in group_names:obj.vertex_groups.new(name=name)
    for i,entries in enumerate(weights):
        for group,weight in entries:obj.vertex_groups[group].add([i],weight,'REPLACE')
    bpy.ops.wm.save_as_mainfile(filepath=str((out/'rigged.blend').resolve()))
    bpy.ops.export_scene.gltf(filepath=str((out/'rigged.glb').resolve()),export_format='GLB',export_animations=False,export_apply=False)
    report={'method':'Extruded two open 15-edge trouser hem rings into tapered inner overlaps, with inherited hem weights.',
            'old_vertices':old_count,'new_vertices':len(verts),'old_faces':old_faces,'new_faces':len(faces),
            'extension_depth':.025,'inner_radius_scale':.8,'original_vertex_positions_changed':False,
            'skeleton_changed':False,'motion_changed':False,'added_material':'CuffInterior',
            'scope':'Hidden inner clothing surface; rest silhouette and outer surface positions preserved.'}
    (out/'lining_result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


main()
