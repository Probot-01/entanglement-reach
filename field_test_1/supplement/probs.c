/* Exact simulation of the experiment 1/2 gate, with gradients. Block of K qubits, L layers: RY(input) on each qubit, RZ(ph), RY(th), CNOT ring. Output <Z> of each qubit.
   V samples are handled side by side. Gradient by running the circuit backwards (adjoint method). */
#include <math.h>
#include <string.h>
#define V 16
typedef float v[V];
static inline void ry(v*r,v*m,int d,int s,const float*c,const float*n){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++){for(int k=0;k<V;k++){float x=r[b][k],y=r[b+s][k],p=m[b][k],q=m[b+s][k];r[b][k]=c[k]*x-n[k]*y;r[b+s][k]=n[k]*x+c[k]*y;m[b][k]=c[k]*p-n[k]*q;m[b+s][k]=n[k]*p+c[k]*q;}}}
static inline void rz(v*r,v*m,int d,int s,float c,float n){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++)for(int k=0;k<V;k++){float x=r[b][k],y=m[b][k];r[b][k]=c*x+n*y;m[b][k]=c*y-n*x;x=r[b+s][k];y=m[b+s][k];r[b+s][k]=c*x-n*y;m[b+s][k]=c*y+n*x;}}
static inline void cnot(v*r,v*m,int d,int c,int t){v z;for(int i=0;i<d;i++)if((i&c)&&!(i&t)){memcpy(z,r[i],sizeof z);memcpy(r[i],r[i|t],sizeof z);memcpy(r[i|t],z,sizeof z);memcpy(z,m[i],sizeof z);memcpy(m[i],m[i|t],sizeof z);memcpy(m[i|t],z,sizeof z);}}
/* gradient of RY angle: Re<l|dRY|r> summed, with r the state after the gate: dRY/dt = -iY/2 -> (-r1/2, r0/2) */
static inline void gy(v*lr,v*lm,v*r,v*m,int d,int s,float*g){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++)for(int k=0;k<V;k++)g[k]+=lr[b+s][k]*r[b][k]-lr[b][k]*r[b+s][k]+lm[b+s][k]*m[b][k]-lm[b][k]*m[b+s][k];}
static inline void gz(v*lr,v*lm,v*r,v*m,int d,int s,float*g){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++)for(int k=0;k<V;k++)g[k]+=lr[b][k]*m[b][k]-lm[b][k]*r[b][k]-lr[b+s][k]*m[b+s][k]+lm[b+s][k]*r[b+s][k];}
/* u: R,B,L,N ; ph,th: R,L,N ; z: R,B,N ; if G: cotangent R,B,N -> du,dph,dth */
void probs(int R,int B,int L,int N,int K,const float*u,const float*ph,const float*th,float*z,float*pr,const float*G,float*du,float*dph,float*dth){
 int D=1<<K,ring=K>2?K:K-1; v r[64],m[64],lr[64],lm[64]; float cu[4][6][V],su[4][6][V],cz[4][6],sz[4][6],ct[4][6][V],st[4][6][V],ns[V];
 for(int R0=0;R0<R;R0++)for(int j=0;j<N/K;j++){
  for(int l=0;l<L;l++)for(int q=0;q<K;q++){int e=R0*L*N+l*N+j*K+q;cz[l][q]=cosf(ph[e]/2);sz[l][q]=sinf(ph[e]/2);float a=cosf(th[e]/2),b=sinf(th[e]/2);for(int k=0;k<V;k++)ct[l][q][k]=a,st[l][q][k]=b;}
  for(int b0=0;b0<B;b0+=V){int w=B-b0<V?B-b0:V;
   for(int l=0;l<L;l++)for(int q=0;q<K;q++)for(int k=0;k<V;k++){float a=k<w?u[(((long)R0*B+b0+k)*L+l)*N+j*K+q]/2:0;cu[l][q][k]=cosf(a);su[l][q][k]=sinf(a);}
   memset(r,0,sizeof(v)*D);memset(m,0,sizeof(v)*D);for(int k=0;k<V;k++)r[0][k]=1;
   for(int l=0;l<L;l++){for(int q=0;q<K;q++){int s=1<<(K-1-q);ry(r,m,D,s,cu[l][q],su[l][q]);rz(r,m,D,s,cz[l][q],sz[l][q]);ry(r,m,D,s,ct[l][q],st[l][q]);}
    for(int q=0;q<ring;q++)cnot(r,m,D,1<<(K-1-q),1<<(K-1-(q+1)%K));}
   for(int i=0;i<D;i++)for(int k=0;k<w;k++)pr[(((long)R0*B+b0+k)*(N/K)+j)*D+i]=r[i][k]*r[i][k]+m[i][k]*m[i][k];
   for(int q=0;q<K;q++){int s=1<<(K-1-q);float o[V]={0};for(int i=0;i<D;i++){float g=(i&s)?-1:1;for(int k=0;k<V;k++)o[k]+=g*(r[i][k]*r[i][k]+m[i][k]*m[i][k]);}for(int k=0;k<w;k++)z[((long)R0*B+b0+k)*N+j*K+q]=o[k];}
   if(!G)continue;
   for(int i=0;i<D;i++){float c[V]={0};for(int q=0;q<K;q++){float g=(i&(1<<(K-1-q)))?-1:1;for(int k=0;k<w;k++)c[k]+=g*G[((long)R0*B+b0+k)*N+j*K+q];}for(int k=0;k<V;k++)lr[i][k]=c[k]*r[i][k],lm[i][k]=c[k]*m[i][k];}
   for(int l=L-1;l>=0;l--){for(int q=ring-1;q>=0;q--){int c=1<<(K-1-q),t=1<<(K-1-(q+1)%K);cnot(r,m,D,c,t);cnot(lr,lm,D,c,t);}
    for(int q=K-1;q>=0;q--){int s=1<<(K-1-q),e=R0*L*N+l*N+j*K+q;float g[V]={0};gy(lr,lm,r,m,D,s,g);for(int k=0;k<w;k++)dth[e]+=g[k];
     for(int k=0;k<V;k++)ns[k]=-st[l][q][k];ry(r,m,D,s,ct[l][q],ns);ry(lr,lm,D,s,ct[l][q],ns);
     memset(g,0,sizeof g);gz(lr,lm,r,m,D,s,g);for(int k=0;k<w;k++)dph[e]+=g[k];rz(r,m,D,s,cz[l][q],-sz[l][q]);rz(lr,lm,D,s,cz[l][q],-sz[l][q]);
     memset(g,0,sizeof g);gy(lr,lm,r,m,D,s,g);for(int k=0;k<w;k++)du[(((long)R0*B+b0+k)*L+l)*N+j*K+q]=g[k];
     for(int k=0;k<V;k++)ns[k]=-su[l][q][k];ry(r,m,D,s,cu[l][q],ns);ry(lr,lm,D,s,cu[l][q],ns);}}
  }}}
