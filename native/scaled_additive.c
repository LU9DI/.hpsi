#include <stdint.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
void sa_set_threads(int t){
#ifdef _OPENMP
 if(t>0) omp_set_num_threads(t);
#else
 (void)t;
#endif
}
/* y[b][i] = sum_sg scale[i][sg] * sum_{j in sg,s} T[b][s][g][codes[s][i][g]]
   T[b][s][g][k] = dot(x[b][g*dim..], codebooks[s][k]) ; codes uint8 K<=256 */
void sa_kernel(const float*x,const uint8_t*codes,const float*cb,
  const float*scales,float*y,float*table,int batch,int m,int n,
  int dim,int group,int stages,int K){
 int G=n/dim, per=group/dim, SG=n/group;
 for(int b=0;b<batch;b++){
  const float*xb=x+(size_t)b*n;
  for(int s=0;s<stages;s++)for(int g=0;g<G;g++){
   float*T=table+(((size_t)b*stages+s)*G+g)*K;
   const float*cb_s=cb+(size_t)s*K*dim; const float*xg=xb+g*dim;
   if(dim==2){float x0=xg[0],x1=xg[1];
     for(int k=0;k<K;k++)T[k]=x0*cb_s[2*k]+x1*cb_s[2*k+1];}
   else for(int k=0;k<K;k++){float a=0;const float*c=cb_s+(size_t)k*dim;
     for(int d=0;d<dim;d++)a+=xg[d]*c[d]; T[k]=a;}}
  float*yb=y+(size_t)b*m;
  #pragma omp parallel for schedule(static) if(m>=2048)
  for(int i=0;i<m;i++){
   float acc=0;
   for(int sg=0;sg<SG;sg++){float a=0;
     for(int j=0;j<per;j++){int g=sg*per+j;
       for(int s=0;s<stages;s++)
         a+=table[(((size_t)b*stages+s)*G+g)*K+codes[((size_t)s*m+i)*G+g]];}
     acc+=a*scales[(size_t)i*SG+sg];}
   yb[i]=acc;}}}

/* Feature 040: batch-tiled variant for prefill (batch>=8), where the
   per-row kernel lost to numpy in 036. TILE rows share each code load;
   table layout [s][g][k][TILE] makes the per-code gather contiguous.
   Same signature; `table` holds stages*G*K*TILE floats. */
#define SA_TILE 8
void sa_kernel_tiled(const float*x,const uint8_t*codes,const float*cb,
  const float*scales,float*y,float*table,int batch,int m,int n,
  int dim,int group,int stages,int K){
 int G=n/dim, per=group/dim, SG=n/group;
 for(int b0=0;b0<batch;b0+=SA_TILE){
  int B=batch-b0<SA_TILE?batch-b0:SA_TILE;
  #pragma omp parallel for schedule(static) if(stages*G>=512)
  for(int t=0;t<stages*G;t++){
   int g=t%G, s=t/G;
   const float*cb_s=cb+(size_t)s*K*dim;
   float*T=table+(size_t)t*K*SA_TILE;
   for(int b=0;b<B;b++){
     const float*xg=x+(size_t)(b0+b)*n+g*dim;
     if(dim==2){float x0=xg[0],x1=xg[1];
       for(int k=0;k<K;k++)T[k*SA_TILE+b]=x0*cb_s[2*k]+x1*cb_s[2*k+1];}
     else for(int k=0;k<K;k++){float a=0;const float*c=cb_s+(size_t)k*dim;
       for(int d=0;d<dim;d++)a+=xg[d]*c[d]; T[k*SA_TILE+b]=a;}}}
  #pragma omp parallel for schedule(static) if(batch*m>=8192)
  for(int i=0;i<m;i++){
   float acc[SA_TILE]={0};
   for(int sg=0;sg<SG;sg++){float a[SA_TILE]={0};
     for(int j=0;j<per;j++){int g=sg*per+j;
       for(int s=0;s<stages;s++){
         const float*Tv=table+(((size_t)s*G+g)*K
             +codes[((size_t)s*m+i)*G+g])*SA_TILE;
         for(int b=0;b<B;b++)a[b]+=Tv[b];}}
     float sc=scales[(size_t)i*SG+sg];
     for(int b=0;b<B;b++)acc[b]+=a[b]*sc;}
   for(int b=0;b<B;b++)y[(size_t)(b0+b)*m+i]=acc[b];}}}

/* Feature 041: chunked-dense prefill. Reconstruct W[chunk][n] from
   codes (transient chunk*n floats, codes stay compressed), then
   y=x@W^T. Gather kernels (036/040) lose at batch>=8 because each
   code does a random table gather per tile; dense FMA vectorizes.
   Compile with -ffast-math for the dot reduction (rel err ~1e-7).
   wbuf holds chunk*n floats. Prefill only; decode batch1 stays 036. */
void sa_dense_chunk(const float*x,const uint8_t*codes,const float*cb,
  const float*scales,float*y,float*wbuf,int batch,int m,int n,
  int dim,int group,int stages,int K,int chunk){
 int G=n/dim, SG=n/group;
 for(int i0=0;i0<m;i0+=chunk){
  int R=m-i0<chunk?m-i0:chunk;
  #pragma omp parallel for schedule(static) if(R*n>=65536)
  for(int r=0;r<R;r++){
   int i=i0+r; float*W=wbuf+(size_t)r*n;
   for(int j=0;j<n;j++)W[j]=0;
   for(int s=0;s<stages;s++){
     const float*cb_s=cb+(size_t)s*K*dim;
     const uint8_t*cr=codes+((size_t)s*m+i)*G;
     for(int g=0;g<G;g++){const float*c=cb_s+(size_t)cr[g]*dim;
       float*Wg=W+g*dim;
       for(int d=0;d<dim;d++)Wg[d]+=c[d];}}
   for(int sg=0;sg<SG;sg++){float sc=scales[(size_t)i*SG+sg];
     float*Wg=W+sg*group;
     for(int j=0;j<group;j++)Wg[j]*=sc;}}
  /* Flatten (b,r) b-major: R alone (chunk<=32) starves threads and
     re-streams x per row; a thread's static slice keeps its x rows
     hot across the R output rows. SIMD reduction for the dot. */
  #pragma omp parallel for schedule(static) if(batch*R>=8192)
  for(int idx=0;idx<batch*R;idx++){
   int b=idx/R, r=idx%R;
   const float*W=wbuf+(size_t)r*n;
   const float*xb=x+(size_t)b*n; float a=0;
   #pragma omp simd reduction(+:a)
   for(int j=0;j<n;j++)a+=xb[j]*W[j];
   y[(size_t)b*m+i0+r]=a;}}}
