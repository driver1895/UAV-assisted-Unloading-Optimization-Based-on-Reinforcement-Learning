// Split the two lateral feedback gains after the last packet. The 4.9G tracking
// law before receipt and the 200 Hz rigid-body integrator stay identical.
#include "../timing/continuation.cpp"

EXPORT int two_version(){return 4909;}

EXPORT void two_roll(int n,int stride,int ng,const double* gain,const int* start,
        const double* pose,const double* pre,const double* post,
        const double* frame,const double* path,double* result) {
    for(int i=0;i<n;++i) {
        const double *gate=frame+8*i,*old=pre+30*i,*p=path+4*stride*i;
        // Cache all possible pre-receipt poses once. No receipt is applied here.
        double history[301][21],cmd[4]={};
        std::copy_n(pose+21*i,21,history[0]);
        int tick=start[i],status=0,h=0;
        while(!status && tick<3000) {
            servo(history[h],tick,old,old,0.,cmd);
            std::copy_n(history[h],21,history[h+1]);
            ++h;
            advance(history[h],tick,status,cmd,gate,p+4*tick,nullptr);
        }
        for(int slot=0;slot<6;++slot) {
            const double* obs=post+30*(i*6+slot);
            const bool use=obs[0]>=start[i] && obs[0]<tick;
            const int index=use?(int(obs[0])-start[i])/10:h;
            for(int a=0;a<ng;++a){
                double state[21];
                std::copy_n(history[index],21,state);
                int t=use?int(obs[0]):tick,done=use?0:status;
                while(!done && t<3000) {
                    const double d=old[1]-state[0];
                    const double eta=max(0.,(d+.16)/max(1.5,state[3]));
                    cmd[0]=min(2.55,max(0.,1.7*(goal[0]-state[0])));
                    for(int k=0;k<2;++k) {
                        double target=offset(old,t,eta,k);
                        target+=gain[2*a+k]*(offset(obs,t,eta,k)-target);
                        if(d<=-.69) target=0.;
                        const double limit=k==0?1.45:1.7;
                        cmd[1+k]=clamp(3.4*(goal[1+k]+target-state[1+k])-.30*state[4+k],-limit,limit);
                    }
                    advance(state,t,done,cmd,gate,p+4*t,nullptr);
                }
                double* r=result+4*((i*6+slot)*ng+a);
                r[0]=done;r[1]=t;r[2]=std::sqrt(dot(state+3));
                r[3]=(state[0]>gate[0]+gate[1]+.23)+(state[0]>gate[4]+gate[5]+.23);
            }
        }
    }
}
