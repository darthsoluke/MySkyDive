"""Qt offscreen OpenGL 3.3 core renderer for Linux and macOS.

All passes use instanced vertex attributes and framebuffer textures. They run
on the macOS 4.1 core profile without compute shaders, image stores or SSBOs.
"""

import sys
from math import radians, tan

import moderngl as gl
import numpy as np
from PyQt6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PyQt6.QtWidgets import QApplication
from render_scene import H, RenderScene, W
from scene import unit

# The renderer shares the same pixels-per-radian, centimetres and ray origin as DXR.
NEAR, FAR = 0.65, 1760.0
KEY = (110, -121, 238)
RIM = (-103, 119, 215)


def _view_projection(eye, basis, tangent, aspect, near, far):
    view = np.eye(4)
    view[:3, :3] = basis
    view[:3, 3] = -basis @ eye
    proj = np.zeros((4, 4))
    proj[0, 0] = 1 / tangent
    proj[1, 1] = aspect / tangent
    proj[2, 2] = (near + far) / (near - far)
    proj[2, 3] = 2 * near * far / (near - far)
    proj[3, 2] = -1
    return proj @ view


def _shadow(eye):
    back = unit(np.array(eye, float) - [22, 6, 94])
    right = unit(np.cross([0, 0, 1], back))
    basis = np.array([right, np.cross(back, right), back])
    return _view_projection(eye, basis, 1.75, 1.0, 35, 740)


def _matrix(m):
    return np.ascontiguousarray(m.T, "f4").tobytes()


class Renderer(RenderScene):
    def __init__(self, world=None):
        super().__init__(world)
        self.app = QApplication.instance() or QApplication([])
        fmt = QSurfaceFormat()
        fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setVersion(*((4, 1) if sys.platform == "darwin" else (3, 3)))
        self.context = QOpenGLContext()
        self.context.setFormat(fmt)
        if not self.context.create():
            raise RuntimeError("无法创建桌面 OpenGL 核心上下文，请检查显卡驱动和图形会话。")
        self.surface = QOffscreenSurface()
        self.surface.setFormat(self.context.format())
        self.surface.create()
        self._current()
        try:
            gl.init_context()
            self.gl = gl.get_context()
            self._allocate()
        finally:
            self.context.doneCurrent()

    def _current(self):
        if not self.context.makeCurrent(self.surface):
            raise RuntimeError("无法激活 OpenGL 离屏渲染表面。")

    def _allocate(self):
        ctx = self.gl
        self.lighting = ctx.program(vertex_shader=_GEOMETRY, fragment_shader=_LIGHTING)
        self.shade_depth = ctx.program(vertex_shader=_SHADOW_VERTEX, fragment_shader=_SHADOW_DEPTH)
        self.instances = np.zeros((len(self.links), 21), "f4")
        self.instances[:, 12:20] = self.palette[self.material_ids]
        self.instances[:, 20] = self.groups

        vb = {
            k: ctx.buffer(np.ascontiguousarray(data, "f4")) for k, data in self.scene.meshes.items()
        }
        self.shirt = vb["shirt"]
        self.draws = []
        # First shade solids, then the tinted liquid, then its enclosing glass.
        # Instance ordering still matches the world when the transforms are applied.
        layers = [[], [], []]
        for glass, key, batch in self.batches:
            if glass:
                liquid = self.instances[batch, 19] == 5
                rows = np.arange(batch.start, batch.stop)
                for order, subset in ((1, rows[liquid]), (2, rows[~liquid])):
                    if len(subset):
                        layers[order].append((True, key, subset))
            else:
                layers[0].append((False, key, batch))
        for transparent, key, batch in layers[0] + layers[1] + layers[2]:
            records = self.instances[batch]
            ib = ctx.buffer(records, dynamic=True)
            lit = ctx.vertex_array(
                self.lighting,
                [
                    (vb[key], "3f 3f", "vertex", "normal"),
                    (
                        ib,
                        "4f 4f 4f 4f 4f 1f /i",
                        "xform0",
                        "xform1",
                        "xform2",
                        "paint",
                        "finish",
                        "groupID",
                    ),
                ],
            )
            shadow = None
            if not transparent:
                shadow = ctx.vertex_array(
                    self.shade_depth,
                    [
                        (vb[key], "3f 12x", "vertex"),
                        (ib, "4f 4f 4f 36x /i", "xform0", "xform1", "xform2"),
                    ],
                )
            self.draws.append((batch, ib, lit, shadow, len(records)))

        self.shadows = []
        for index, (name, eye) in enumerate((("key", KEY), ("rim", RIM))):
            tex = ctx.depth_texture((2048, 2048))
            tex.compare_func = "<="
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (gl.LINEAR, gl.LINEAR)
            m = _matrix(_shadow(eye))
            self.lighting[name + "VP"].write(m)
            self.lighting[name + "Position"].value = eye
            self.lighting[name + "Shadow"].value = index
            self.shadows.append((ctx.framebuffer(depth_attachment=tex), m))

        def texture(components, dtype):
            t = ctx.texture((W, H), components, dtype=dtype)
            t.repeat_x = t.repeat_y = False
            if dtype == "u4":
                t.filter = (gl.NEAREST, gl.NEAREST)
            return t

        self.hdr = texture(4, "f2")
        self.surface_info = texture(4, "f2")
        self.object_id = texture(1, "u4")
        self.depth = ctx.depth_texture((W, H))
        self.depth.repeat_x = self.depth.repeat_y = False
        self.depth.compare_func = ""
        self.depth.filter = (gl.NEAREST, gl.NEAREST)
        self.geometry = ctx.framebuffer([self.hdr, self.surface_info, self.object_id], self.depth)
        self.resolved = texture(4, "f2")
        self.light_buffer = ctx.framebuffer([self.resolved])
        self.output = ctx.framebuffer([texture(1, "u4"), texture(1, "u4")])
        self.gather = ctx.program(vertex_shader=_QUAD, fragment_shader=_GATHER)
        self.film = ctx.program(vertex_shader=_QUAD, fragment_shader=_FILM)
        self.pass1 = ctx.vertex_array(self.gather, [])
        self.pass2 = ctx.vertex_array(self.film, [])
        for prog, samplers in (
            (self.gather, ("illumination", "normals", "depthMap")),
            (self.film, ("radiance", "ids", "depthMap")),
        ):
            for i, name in enumerate(samplers):
                prog[name].value = i
            prog["planes"].value = (NEAR, FAR)

    def render(self, transforms, camera, vertices, moving):
        self._current()
        try:
            self._render(transforms, camera, vertices)
        finally:
            self.context.doneCurrent()

    def _render(self, transforms, camera, vertices):
        ctx = self.gl
        if vertices is not None:
            self.shirt.write(vertices)
        self.instances[:, :12] = transforms.reshape(-1, 12)
        for batch, ib, _, _, _ in self.draws:
            ib.write(self.instances[batch])
        ctx.enable_only(gl.DEPTH_TEST)
        for fbo, projection in self.shadows:
            fbo.use()
            fbo.clear(depth=1)
            self.shade_depth["vp"].write(projection)
            for _, _, _, shadow, count in self.draws:
                if shadow is not None:
                    shadow.render(instances=count)

        tangent = tan(radians(camera.fov) * 0.5)
        vp = _view_projection(camera.eye, camera.basis(), tangent, W / H, NEAR, FAR)
        self.geometry.use()
        self.geometry.clear(depth=1)
        for i, (fbo, _) in enumerate(self.shadows):
            fbo.depth_attachment.use(i)
        self.lighting["vp"].write(_matrix(vp))
        self.lighting["eye"].value = tuple(camera.eye)
        self.lighting["lamps"].value = tuple(self.lamps)
        for transparent in (False, True):
            if transparent:
                # Integer MRTs bypass colour blending: the nearest transparent
                # surface still owns the depth and object ID used by the HUD.
                ctx.enable(gl.BLEND)
                ctx.blend_func = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
            for _, _, lit, shadow, count in self.draws:
                if transparent == (shadow is None):
                    lit.render(instances=count)

        ctx.enable_only(0)
        self.light_buffer.use()
        self.hdr.use(0)
        self.surface_info.use(1)
        self.depth.use(2)
        self.gather["vp"].write(_matrix(vp))
        self.gather["invVP"].write(_matrix(np.linalg.inv(vp)))
        self.gather["eye"].value = tuple(camera.eye)
        self.pass1.render(vertices=3)

        self.output.use()
        self.resolved.use(0)
        self.object_id.use(1)
        self.depth.use(2)
        self.film["focus"].value = (
            np.linalg.norm(camera.at - camera.eye),
            2.25 / camera.aperture,
            tangent,
        )
        self.pass2.render(vertices=3)
        for i in (0, 1):
            self.output.read_into(
                self.buffer[i], components=1, attachment=i, dtype="u4", alignment=4
            )

    def close(self):
        self._current()
        self.gl.release()
        self.context.doneCurrent()
        self.surface.destroy()
        self.context.deleteLater()


_QUAD = """#version 330 core
void main() {
    vec2 xy=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(xy*2.-1.,0.,1.);
}
"""

_TRANSFORM = """#version 330 core
uniform mat4 vp;
in vec3 vertex;
in vec4 xform0, xform1, xform2;
vec3 world() {
    vec4 v=vec4(vertex,1.);
    return vec3(dot(xform0,v),dot(xform1,v),dot(xform2,v));
}
"""
_SHADOW_VERTEX = (
    _TRANSFORM
    + """
void main(){ gl_Position=vp*vec4(world(),1.); }
"""
)
_SHADOW_DEPTH = """#version 330 core
void main(){}
"""
_GEOMETRY = (
    _TRANSFORM
    + """
in vec3 normal;
in vec4 paint,finish;
in float groupID;
out vec3 P,N,local;
flat out vec4 coat,base;
flat out uint objectID;
void main() {
    mat3 transposeM=mat3(xform0.xyz,xform1.xyz,xform2.xyz);
    P=world();
    N=normalize(inverse(transposeM)*normal);
    mat3 m=transpose(transposeM);
    local=vertex*vec3(length(m[0]),length(m[1]),length(m[2]));
    base=paint; coat=finish;
    if(finish.w==10.) {
        if(gl_VertexID/3<int(finish.x))base.rgb=vec3(.85,.818,.752);
        coat.x=0.; coat.w=4.;
    }
    objectID=uint(groupID);
    gl_Position=vp*vec4(P,1.);
}
"""
)

_LIGHTING = """#version 330 core
uniform mat4 keyVP, rimVP;
uniform vec3 eye, keyPosition, rimPosition;
uniform vec4 lamps;
uniform sampler2DShadow keyShadow, rimShadow;
in vec3 P,N,local;
flat in vec4 coat,base;
flat in uint objectID;
layout(location=0) out vec4 light;
layout(location=1) out vec4 attributes;
layout(location=2) out uint id;

float saturate(float f){ return clamp(f,0.,1.); }
float noise(vec2 uv) {
    vec3 q=fract(uv.xyx*vec3(.1031,.1030,.0973));
    q+=dot(q,q.yxz+33.33);
    return fract((q.x+q.y)*q.z)-.5;
}
float shadow(sampler2DShadow sm,mat4 vp,vec3 p,float slope) {
    vec4 xyz=vp*vec4(p,1.);
    if(xyz.w<=0.)return 1.;
    vec3 q=xyz.xyz/xyz.w*.5+.5;
    if(any(greaterThan(abs(q-.5),vec3(.498))))return 1.;
    q.z-=.00014+.00048*slope;
    // Four bilinear taps, wider toward the room floor.
    float r=(.76+1.28*(1.-smoothstep(0.,82.,p.z)))/2048.;
    vec2 d=vec2(.9,.45)*r;
    vec2 e=vec2(-d.y,d.x);
    return .25*(texture(sm,q+vec3(d,0))+texture(sm,q-vec3(d,0))+
                texture(sm,q+vec3(e,0))+texture(sm,q-vec3(e,0)));
}

// Broad GGX lobes account for the finite size of the lab's ceiling softboxes.
vec3 direct(vec3 albedo,float metal,float rough,vec3 v,vec3 n,vec3 source,vec3 flux,float spread) {
    vec3 delta=source-P, l=normalize(delta), h=normalize(l+v);
    float nl=saturate(dot(n,l)),nv=saturate(dot(n,v)),nh=saturate(dot(n,h));
    float a=min(1.,rough+spread),a2=a*a*a*a;
    float den=(nh*nh*(a2-1.)+1.);
    float D=a2/(3.14159*den*den);
    float k=(a+1.)*(a+1.)*.125;
    float G=.25/(mix(nl,1.,k)*mix(nv,1.,k));
    vec3 F0=mix(vec3(.04),albedo,metal);
    vec3 F=F0+(1.-F0)*pow(1.-saturate(dot(v,h)),5.);
    return flux*nl*(2./(1.+dot(delta,delta)/82000.))*
           (albedo*(1.-metal)*(1.-F)*.31831+F*D*G);
}

vec3 environment(vec3 ray,float rough) {
    vec3 c=mix(vec3(.064,.094,.114),vec3(.32,.39,.53),ray.z*.5+.5);
    if(ray.z>.08){
        vec2 xy=P.xy+ray.xy*(300.-P.z)/ray.z;
        float l=abs(fract((xy.y+52.)/171.+.5)-.5)*171.;
        c+=vec3(2.82,3.37,3.89)*(1.-smoothstep(3.,9.+rough*32.,l))*
            (1.-smoothstep(150.,260.,abs(xy.x-60.)));
    }
    if(ray.y<-.05){
        vec2 xz=P.xz+ray.xz*(-349.-P.y)/ray.y;
        float edge=max(abs(xz.x-60.)-319.,abs(xz.y-191.)-82.);
        c+=vec3(1.32,1.82,2.42)*(1.-smoothstep(-14.,16.+rough*50.,edge));
    }
    return c;
}

void main(){
    id=objectID;
    vec3 v=normalize(eye-P);
    vec3 n=normalize(N);
    if(dot(n,v)<0.)n=-n;
    vec3 albedo=base.rgb;
    float rough=base.a,metal=coat.x,emit=coat.y,opacity=coat.z;
    int layer=int(coat.w);
    float nv=saturate(dot(n,v));
    float grazing=pow(1.-nv,4.);
    vec3 ray=reflect(-v,n);
    vec3 env=environment(ray,rough);
    attributes=vec4(n,rough);
    if(emit>0.) {
        light=vec4(albedo*.75*emit,1.);
        return;
    }
    if(opacity<.99){
        // Dielectric edge highlights and tinted transmission on the nested
        // glass, liquid and amber shells. Depth writes preserve pickability.
        float fresnel=.045+.955*grazing;
        float band=dot(ray,normalize(vec3(.96,-.52,.39)));
        env+=vec3(3.8,4.15,4.52)*smoothstep(.946,.997,band);
        env+=vec3(1.6,1.28,.89)*smoothstep(.72,1.,dot(ray,normalize(vec3(-1.,.4,.66))));
        float coverage=mix(opacity,.95,fresnel);
        if(layer==5 || layer==6)coverage=mix(.67,.95,fresnel);
        vec3 glass=albedo*(.42+.31*saturate(n.z+.35));
        light=vec4(mix(glass,env,fresnel/coverage),coverage);
        return;
    }
    vec2 uv=local.xy+vec2(.427,-.714)*local.z;
    float footprint=max(length(dFdx(local)),length(dFdy(local)));
    float fine=1.-smoothstep(.04,.22,footprint);
    float grain=noise(floor(uv*8.))*fine;
    if(layer==1){
        albedo*=.974+.048*grain;
        rough=mix(rough+.035+.073*grain,.21,grazing);
        metal*=.34;
    }else if(layer==2){
        float s=local.z+.37*local.x+.19*local.y;
        float streak=noise(floor(vec2(7.*s,uv.y*.19)))*fine;
        albedo*=.94+.12*streak;
        rough+=.056+.10*streak;
    }else if(layer==3){
        vec2 q=P.xy;
        vec2 pos=abs(fract((q-vec2(36.5,19.5))*.2+.5)-.5)*5.;
        vec2 px=max(fwidth(q),vec2(.012));
        vec2 mark=(1.-smoothstep(vec2(.012),.016+px*.83,pos))*min(vec2(.9),.05/px);
        float ink=max(mark.x,mark.y);
        albedo=albedo*(.97+.12*grain)+ink*vec3(.11,.149,.168);
        rough+=.04+.14*ink;
    }else if(layer==4){
        vec2 st=local.xy+local.z*vec2(-.85,.4);
        float weave=sin(st.x*27.6)*sin(st.y*32.4)*fine;
        albedo*=.965+.16*weave+.18*grain+.31*grazing;
        rough=.9;
    }else if(layer==7){
        albedo*=1.+.2*grain+.12*grazing;
        rough+=.052+.11*grain;
    }else if(layer==9){
        albedo*=1.+.025*noise(floor(P.xy*.18));
        rough+=.09;
    }
    vec3 keyDir=normalize(keyPosition-P), rimDir=normalize(rimPosition-P);
    float k=shadow(keyShadow,keyVP,P+.09*n,1.-saturate(dot(n,keyDir)));
    float r=shadow(rimShadow,rimVP,P+.09*n,1.-saturate(dot(n,rimDir)));
    float zone=1.-smoothstep(60.,210.,length((P-vec3(22,6,100))*vec3(1.,.84,1.14)));
    vec4 offset=vec4(-221.,-52.,121.,272.)-P.y;
    vec4 weights=1./(1.+offset*offset*.00014);
    float power=.22+.78*dot(lamps,weights)/dot(weights,vec4(1.));
    vec3 c=direct(albedo,metal,rough,v,n,keyPosition,vec3(2.38,3.02,3.96),.206)*k*(.175+.825*zone)
          +direct(albedo,metal,rough,v,n,rimPosition,vec3(4.97,2.5,1.056),.178)*r*(.116+.884*zone)
          +direct(albedo,metal,rough,v,n,vec3(210,76,174),vec3(.37,.47,.56),.32)*(.32+zone*.68);
    c*=power;
    vec3 beam=normalize(vec3(-.52,-1.,.37));
    vec3 target=P+beam*max(1.,P.y+338.)/abs(beam.y);
    float slat=abs(fract((target.z-184.)/11.+.5)-.5);
    float shade=mix(1.,smoothstep(.052,.24,slat),smoothstep(180.,193.,target.z));
    float daylight=shade*smoothstep(96.,140.,target.z)*(1.-smoothstep(257.,284.,target.z));
    c+=direct(albedo,metal,rough,v,n,target,vec3(3.44,1.86,.92),.153)*daylight*(.68*zone+.32);
    vec3 bounce=mix(vec3(.064,.082,.11),vec3(.27,.32,.41),n.z*.5+.5);
    c+=albedo*(1.-metal)*bounce*(.32+.68*power);
    vec3 f=mix(vec3(.038),albedo,metal);
    c+=env*mix(f,vec3(1.),grazing)*(1.-smoothstep(.2,.75,rough))*.85;
    float rail=exp(-abs(P.x+241.)*.021)*smoothstep(50.,100.,P.z)*(1.-smoothstep(150.,211.,P.z));
    c+=rail*vec3(.074,.218,.298)*albedo;
    light=vec4(min(c,vec3(12.)),1.);
}
"""

_DEPTH = """#version 330 core
uniform sampler2D depthMap;
uniform vec2 planes;
float distanceZ(float d){
    return planes.x*planes.y / mix(planes.y,planes.x,d);
}
"""

_GATHER = (
    _DEPTH
    + """
uniform sampler2D illumination, normals;
uniform mat4 vp, invVP;
uniform vec3 eye;
layout(location=0) out vec4 resolved;
vec3 positionAt(vec2 uv,float depth){
    vec4 world=invVP*vec4(uv*2.-1.,depth*2.-1.,1.);
    return world.xyz/world.w;
}
void main(){
    vec2 pixel=1./vec2(textureSize(depthMap,0));
    vec2 uv=gl_FragCoord.xy*pixel;
    float z=texture(depthMap,uv).r;
    vec3 origin=positionAt(uv,z);
    vec3 radiance=texture(illumination,uv).rgb;
    vec4 info=texture(normals,uv);
    vec3 normal=normalize(info.xyz);
    // Eight screen-space horizon probes for local contact and colour bleed.
    float radius=clamp(4900./distanceZ(z),6.,56.);
    float occluded=0.;
    vec3 bounce=vec3(0.);
    vec2 d=vec2(.6,.8);
    for(int i=0;i<8;i++){
        d=mat2(-.73737,.67549,-.67549,-.73737)*d;
        vec2 test=uv+d*pixel*(2.+float(i)*radius*.125);
        vec3 delta=positionAt(test,texture(depthMap,test).r)-origin;
        float dist=length(delta);
        float factor=max(0.,dot(normal,delta)/max(.01,dist)-.08)*(1.-smoothstep(.2,9.,dist));
        occluded+=factor;
        bounce+=factor*min(texture(illumination,test).rgb,vec3(1.2));
    }
    radiance=radiance*(1.-min(.53,.116*occluded))+.017*bounce;
    // Reflections are strongest on the worktop and the smooth floor.
    if(info.w<.52 && normal.z>.75 && origin.z<84. && z<1.){
        vec3 ray=reflect(normalize(origin-eye),normal);
        vec3 start=origin+normal*.13;
        for(int i=1;i<=12;i++){
            float t=float(i*i)*.51;
            vec4 pos=vp*vec4(start+ray*t,1.);
            vec2 sampleUV=.5+.5*pos.xy/pos.w;
            if(pos.w<=0.||any(greaterThan(abs(sampleUV-.5),vec2(.496))))break;
            float gap=pos.w-distanceZ(texture(depthMap,sampleUV).r);
            if(gap>0. && gap<.3+1.27*float(i)){
                float edge=1.-smoothstep(.4,.50,max(abs(sampleUV.x-.5),abs(sampleUV.y-.5)));
                float k=edge*(1.-smoothstep(.12,.53,info.w))*(1.-smoothstep(36.,76.,t));
                vec2 spread=pixel*info.w*sqrt(t)*1.8;
                vec3 hit=texture(illumination,sampleUV).rgb;
                hit+=texture(illumination,sampleUV+spread).rgb;
                hit+=texture(illumination,sampleUV-spread).rgb;
                radiance+=min(hit*.3333,vec3(1.7))*.14*k;
                break;
            }
        }
    }
    resolved=vec4(radiance,1.);
}
"""
)

_FILM = (
    _DEPTH
    + """
uniform sampler2D radiance;
uniform usampler2D ids;
uniform vec3 focus;
layout(location=0) out uint rgbx;
layout(location=1) out uint identity;
vec3 toneMap(vec3 c){
    c=max(c,vec3(0.));
    return pow(clamp(c*(2.51*c+.03)/(c*(2.43*c+.59)+.14),0.,1.),vec3(1./2.2));
}
void main(){
    ivec2 size=textureSize(ids,0);
    // OpenGL's first row becomes Qt's top row in both attachments.
    ivec2 p=ivec2(gl_FragCoord.xy);
    p.y=size.y-1-p.y;
    vec2 pixel=1./vec2(size);
    vec2 uv=(vec2(p)+.5)*pixel;
    uint groupID=texelFetch(ids,p,0).r;
    uint rim=0u;
    const ivec2 sides[4]=ivec2[4](ivec2(1,0),ivec2(-1,0),ivec2(0,1),ivec2(0,-1));
    for(int i=0;i<4;i++){
        for(int k=0;k<3;k++){
            ivec2 tap=clamp(p+sides[i]*(1<<k),ivec2(0),size-1);
            if(texelFetch(ids,tap,0).r!=groupID){
                rim=max(rim,uint(3-k));
                break;
            }
        }
    }
    float axial=distanceZ(texelFetch(depthMap,p,0).r);
    vec2 slope=(uv-.5)*vec2(size)*(2.*focus.z/float(size.x));
    float cm=axial*sqrt(1.+dot(slope,slope));
    identity=groupID|(rim<<8)|(uint(clamp(round(cm*10.),0.,65535.))<<16);

    vec3 c=texture(radiance,uv).rgb;
    vec3 n=texture(radiance,uv+vec2(0,pixel.y)).rgb;
    vec3 s=texture(radiance,uv-vec2(0,pixel.y)).rgb;
    vec3 e=texture(radiance,uv+vec2(pixel.x,0)).rgb;
    vec3 w=texture(radiance,uv-vec2(pixel.x,0)).rgb;
    vec3 luma=vec3(.26,.62,.12);
    float contrast=dot(max(max(n,s),max(e,w))-min(min(n,s),min(e,w)),luma);
    float blend=(.004+abs(dot(e-w,luma)))/(.008+abs(dot(e-w,luma))+abs(dot(n-s,luma)));
    vec3 along=mix(e+w,n+s,.22+.56*blend)*.5;
    c=mix(c,along,.41*smoothstep(.045,.24,contrast));

    float blur=min(5.5,focus.y*abs(1.-focus.x/max(axial,1.))*float(size.x)/(2.*focus.z*focus.x));
    vec3 halo=vec3(0.),lens=vec3(0.);
    vec2 d=vec2(.6,.8);
    for(int k=0;k<12;k++){
        d=mat2(-.73737,.67549,-.67549,-.73737)*d;
        halo+=max(vec3(0.),texture(radiance,uv+d*pixel*(2.8+float(k)*1.13)).rgb-1.7);
        if(blur>.5)lens+=texture(radiance,uv+d*pixel*blur*sqrt((float(k)+.5)/12.)).rgb;
    }
    if(blur>.5)c=mix(c,lens/12.,smoothstep(.5,2.9,blur)*.9);
    vec2 edge=uv-.5;
    c=toneMap((c+halo*.0023)*.71*(1.-.83*dot(edge,edge)));
    c=clamp(c*1.035-.019,0.,1.);
    c+=vec3(.009,.015,.026)*(1.-c);
    uvec3 b=uvec3(round(c*255.));
    rgbx=b.x|(b.y<<8)|(b.z<<16)|0xff000000u;
}
"""
)
