// Optional CPU batch kernel. Python checks the exact array types and shapes on entry.
// Constants and integration order follow research/v4/flight.py and dynamic/scene.py.
#include <algorithm>
#include <cmath>
#include <limits>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
using std::min;
using std::max;
using std::clamp;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double ext[3]={20.,6.,4.8}, goal[3]={19.,3.,2.4}, rad=.23;
constexpr double inertia[3]={.006,.006,.011};
inline double dot(const double *v) {
    return v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
}
inline double wrap(double angle) { return std::atan2(std::sin(angle),std::cos(angle)); }

// A translating frame fills the cross-section outside its opening. Intersect the
// segment's x slab first. On that interval the relative y,z paths are affine.
double sweep(const double *p,const double *v,const double *frame,const double *centers,int &status){
    double bound=inf, hit=inf;
    for(int k=0;k<3;k++){
        if(p[k]<=rad || p[k]>=ext[k]-rad) bound=0.;
        if(v[k]!=0.) bound=min(bound,((v[k]>0?ext[k]-rad:rad)-p[k])/v[k]);
    }
    for(int gate=0;gate<2;gate++){
        const double *g=frame+4*gate,*o=centers+2*gate;
        double left=g[0]-rad-p[0],right=g[0]+g[1]+rad-p[0];
        double a=0.,b=1.;
        if(std::abs(v[0])<1e-12){
            if(left>0 || right<0) continue;
        }else{
            left/=v[0]; right/=v[0];
            a=max(a,min(left,right)); b=min(b,max(left,right));
            if(a>b)continue;
        }
        for(int j=0;j<2;j++){
            double delta=v[j+1]-(o[j+4]-o[j]),start=p[j+1]-o[j],limit=g[2+j]-rad;
            if(std::abs(start+delta*a)>=limit)hit=min(hit,a);
            else if(std::abs(start+delta*b)>=limit && delta!=0.)
                hit=min(hit,(std::copysign(limit,delta)-start)/delta);
        }
    }
    if(bound<=1 && bound<hit){status=3;return bound;}
    if(hit<=1){status=2;return hit;}
    return 1.;
}

void rotate(double *r,const double *a){
    const double n=std::sqrt(dot(a));
    const double S=n<1e-9?1.:std::sin(n)/n;
    const double C=n<1e-9?0.:(1.-std::cos(n))/(n*n);
    const double x=a[0],y=a[1],z=a[2];
    const double m[9]={1-C*(y*y+z*z),C*x*y-S*z,C*x*z+S*y,
        C*x*y+S*z,1-C*(x*x+z*z),C*y*z-S*x,
        C*x*z-S*y,C*y*z+S*x,1-C*(x*x+y*y)};
    for(int i=0;i<3;i++){
        double *row=r+3*i;
        double u=row[0],v=row[1],w=row[2];
        for(int j=0;j<3;j++)row[j]=u*m[j]+v*m[3+j]+w*m[6+j];
    }
}

void advance(double *p,int &tick,int &status,const double *cmd,const double *g,const double *centers,double *trace=nullptr){
    double *v=p+3,*r=p+6,*w=p+15;
    double force=0.,torque[3]={};
    constexpr double dt=.005;
    const double ratio=3./max(3.,std::sqrt(dot(cmd)));
    for(int i=0;i<10 && !status;i++){
        if(i%2==0){
            double a[3],tilt[3];
            for(int j=0;j<3;j++)a[j]=(ratio*cmd[j]-v[j])/.18;
            double scale=3./max(3.,std::sqrt(dot(a)));
            for(double &u:a)u*=scale;
            a[2]+=9.81;
            double length=std::sqrt(dot(a));
            for(int k=0;k<3;k++)tilt[k]=r[k]*a[0]+r[k+3]*a[1]+r[k+6]*a[2];
            force=clamp(tilt[2],0.,19.62);
            double target[3]={-16.*tilt[1]/length,16.*tilt[0]/length,clamp(5.*wrap(cmd[3]-p[18]),-1.5,1.5)};
            for(int j=0;j<3;j++)torque[j]=clamp(45.*inertia[j]*(target[j]-w[j]),-.6,.6);
        }
        double acc[3],d[3],dw[3],ang[3];
        for(int j=0;j<3;j++){
            acc[j]=force*r[3*j+2]-(j==2?9.81:0.);
            d[j]=(v[j]+.5*dt*acc[j])*dt;
            int b=(j+1)%3,c=(j+2)%3;
            dw[j]=(torque[j]-w[b]*w[c]*(inertia[c]-inertia[b]))/inertia[j];
        }
        const double f=sweep(p,d,g,centers+4*i,status);
        double h=dt*f,dist=0.;
        for(int j=0;j<3;j++){
            p[j]+=f*d[j]; v[j]+=h*acc[j];
            ang[j]=(w[j]+.5*h*dw[j])*h; w[j]+=h*dw[j];
            dist+=(p[j]-goal[j])*(p[j]-goal[j]);
        }
        if(trace) std::copy_n(p,3,trace+3*i);
        rotate(r,ang);
        double yaw=std::atan2(r[3],r[0]);
        p[19]=wrap(yaw-p[18])/max(1e-12,h);p[18]=yaw;
        ++tick;
        p[20]=dist<=.25?p[20]+1:0.;
        if(!status && p[20]>=100) status=1;
        if(!status && tick>=3000) status=4;
    }
}
}
EXPORT int an_version(){return 4301;}
EXPORT void an_step(int n,double *pose,int *ticks,int *status,const double *cmd,const double *frames,const double *centers){
    for(int i=0;i<n;i++) if(!status[i])
        advance(pose+21*i,ticks[i],status[i],cmd+4*i,frames+8*i,centers+44*i);
}
// Optional evaluation trace. Each active lane writes the position after each
// executed 5 ms segment. Early termination leaves the unused suffix untouched.
EXPORT void an_trace(int n,double *pose,int *ticks,int *status,const double *cmd,const double *frames,const double *centers,double *xyz){
    for(int i=0;i<n;i++) if(!status[i])
        advance(pose+21*i,ticks[i],status[i],cmd+4*i,frames+8*i,centers+44*i,xyz+30*i);
}
EXPORT void an_depth(int n,int pixels,const double *pos,const double *dirs,const double *boxes,
                     double near_dist,double far_dist,double *end,unsigned char *hit){
    for(int i=0;i<n;i++){
        const double *p=pos+3*i;
        for(int j=0;j<pixels;j++){
            int idx=i*pixels+j;
            const double *d=dirs+3*idx;
            double dist=inf,iv[3];
            for(int k=0;k<3;k++){
                iv[k]=std::abs(d[k])<1e-12?0.:1./d[k];
                if(iv[k])dist=min(dist,((d[k]>0?ext[k]:0.)-p[k])*iv[k]);
            }
            for(int a=0;a<8;a++){
                const double *b=boxes+48*i+6*a;
                double t0=-inf,t1=inf;
                for(int k=0;k<3;k++){
                    if(iv[k]==0.){
                        if(b[k]>p[k] || b[k+3]<p[k]){t0=inf;break;}
                    }else{
                        double m=(b[k]-p[k])*iv[k],q=(b[k+3]-p[k])*iv[k];
                        t0=max(t0,min(m,q));t1=min(t1,max(m,q));
                    }
                    if(t0>t1 || t0>=dist) break;
                }
                if(t0>0. && t0<=t1)dist=min(dist,t0);
            }
            bool known=std::isfinite(dist)&&dist>=near_dist;
            hit[idx]=static_cast<unsigned char>(known && dist<=far_dist);
            end[idx]=known?min(far_dist,dist):0.;
        }
    }
}
