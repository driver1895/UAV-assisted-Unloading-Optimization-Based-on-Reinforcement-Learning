// The exact, previously validated integrator, compiled into the 4.9G extension.
// No edits to the frozen parent. No Python-to-native calls inside the 20 Hz loop.
#include "../dynamic/dynamics.cpp"

namespace {
// A row is [delivery_tick, observed_plane_x, have_y, have_z, 13 pairs of offsets].
// Only the delivered tracker state contributes to the commanded velocity.
inline double offset(const double* obs, int tick, double eta, int axis) {
    if (obs[2+axis] == 0) return 0.;
    const double index=clamp((tick/200.+eta-obs[0]/200.)/.2,0.,12.);
    const int j=min(11,int(index));
    const double* z=obs+4+2*j+axis;
    return z[0]+(index-j)*(z[2]-z[0]);
}

inline void servo(const double* p,int tick,const double* pre,const double* post,
                  double gain,double* cmd) {
    const bool fresh=post[0]>=0 && tick>=post[0];
    const double d=pre[1]-p[0];
    const double eta=max(0.,(d+.16)/max(1.5,p[3]));
    cmd[0]=min(2.55,max(0.,1.7*(goal[0]-p[0])));
    for(int k=0;k<2;++k) {
        double target=offset(pre,tick,eta,k);
        if(fresh) target+=gain*(offset(post,tick,eta,k)-target);
        if(d<=-.69) target=0.;
        const double u=3.4*(goal[1+k]+target-p[1+k])-.30*p[4+k];
        const double limit=k==0?1.45:1.7;
        cmd[1+k]=clamp(u,-limit,limit);
    }
}
}

EXPORT int timing_version(){return 4907;}

// Each flight has its own context and motion field. The caller verifies bounds.
// keys, path, frame, and contact are never inputs to servo().
EXPORT void timing_roll(int n, int stride, const int* layout, const int* branch,
        const double* gain, const int* start, const double* pose, const double* pre,
        const double* post, const double* frame, const double* path, double* result) {
    for(int i=0;i<n;++i){
        const int j=layout[i], b=branch[i];
        const double *g=frame+8*j;
        double state[21],cmd[4]={},trace[30];
        std::copy_n(pose+21*j,21,state);
        int tick=start[j],status=0,front=-1;
        while(!status && tick<3000) {
            const int before=tick;
            servo(state,tick,pre+30*j,post+30*b,gain[i],cmd);
            advance(state,tick,status,cmd,g,path+4*(stride*j+before),front<0?trace:nullptr);
            if(front<0) {
                for(int k=0;k<tick-before;++k) {
                    if(trace[3*k]>=g[4]-.23-1e-7){front=before+k+1;break;}
                }
            }
        }
        double *r=result+8*i;
        r[0]=status; r[1]=tick; r[2]=std::sqrt(dot(state+3)); r[3]=front;
        r[4]=state[0];r[5]=state[1];r[6]=state[2];
        r[7]=(state[0]>g[0]+g[1]+.23)+(state[0]>g[4]+g[5]+.23);
    }
}
