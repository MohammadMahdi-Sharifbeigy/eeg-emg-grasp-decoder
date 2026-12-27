suppressPackageStartupMessages({library(ggplot2);library(dplyr);library(tidyr);library(patchwork);library(mgcv)})
SP <- commandArgs(TRUE)[1]; rd <- function(f) as_tibble(read.csv(f, check.names = FALSE))
TD <- "paper/eeg_decoder/results/tidy/"; MUS <- c("AD","BR","FD","ED","FDI")
S <- list(
 A = list(name="A", bg="white", panel="white", grid=NA, dec="#1F5FA8", cue="#8A8F98", event="#3A3F47", null="#C9CDD3", rec="#D9DCE1",
          ramp=c("#FFFFFF","#C6D9EE","#5F97CC","#123F73"), reach=NA, hold=NA, violin=FALSE, contour=FALSE, ink="#22262B", mute="#6B7078"),
 B = list(name="B", bg="white", panel="white", grid="#ECEDF2", dec="#4B3F9E", cue="#D9820F", event="#5B6470", null="#BFC4CC", rec="#D8D5EA",
          ramp=c("#FFFFFF","#DCD3EE","#8F78C4","#33206B"), reach="#FDF3E1", hold="#F0EEF9", violin=TRUE, contour=TRUE, ink="#241F3D", mute="#6A6880"),
 C = list(name="C", bg="#FBF9F4", panel="#F3EFE6", grid="#FFFFFF", dec="#0F766E", cue="#EE9A5F", event="#2F3546", null="#C9C0AF", rec="#D8CFBD",
          ramp=c("#F7F3EA","#BFE0D4","#3E9C8F","#083F43"), reach="#F6E3D6", hold="#E3EDE6", violin=TRUE, contour=TRUE, ink="#2B2A26", mute="#7A7468"))
th <- function(s) theme_minimal(base_size=7, base_family="Arial") + theme(
  text=element_text(colour=s$ink), axis.text=element_text(colour=s$mute, size=6.2), axis.title=element_text(size=7),
  panel.grid.minor=element_blank(), panel.grid.major.x=element_blank(),
  panel.grid.major.y= if (is.na(s$grid)) element_blank() else element_line(colour=s$grid, linewidth=.35),
  panel.background=element_rect(fill=s$panel, colour=NA), plot.background=element_rect(fill=s$bg, colour=NA),
  axis.line= if (s$name=="C") element_blank() else element_line(colour=s$ink, linewidth=.3), axis.ticks= if (s$name=="C") element_blank() else element_line(colour=s$ink, linewidth=.3),
  axis.ticks.length=unit(1.8,"pt"), strip.text=element_text(face="bold", size=7, colour=s$ink), legend.title=element_text(size=6.2), legend.text=element_text(size=6),
  plot.tag=element_text(face="bold", size=9.5, colour=s$ink, hjust=0, vjust=1, margin=margin(0,0,0,0)), plot.tag.position=c(0.004,0.998), plot.title=element_text(face="plain", size=7.4, colour=s$ink, margin=margin(1.5,0,4,11)), plot.title.position="plot",
  plot.margin=margin(4,5,3,3))


s <- S$B; GRP <- c(sensorimotor="#4B3F9E", edge="#D9820F", other="#9AA0AA"); dark <- "#8C87A6"
pal <- colorRampPalette(s$ramp)(256); warm <- colorRampPalette(c("#FFFFFF","#FBE3C0","#E59A35","#7A3E06"))(256)
xy <- rd(paste0(TD,"electrode_xy.csv")); N <- 160
gr <- expand.grid(x=seq(-1,1,length.out=N), y=seq(1,-1,length.out=N)); inside <- gr$x^2+gr$y^2<=1
surface <- function(name, v) { d <- xy[match(name,xy$name),]; d$v <- v; z <- predict(gam(v~s(x,y,k=30,bs="tp"), data=d, sp=.002), gr); z[!inside] <- NA; matrix(z,N,N) }
head_plot <- function(name, v, lims, ramp=pal, ring=NULL, title=NULL, tag=NULL, lab=NULL, brk=lims, contour=TRUE, small=FALSE, lw=.5) {
  z <- surface(name,v); k <- pmin(pmax((z-lims[1])/diff(lims),0),1); im <- matrix(ramp[1+round(k*255)],N,N); im[is.na(z)] <- NA; a <- seq(0,2*pi,length.out=200); e <- xy[match(name,xy$name),]
  g <- ggplot() + annotation_raster(as.raster(t(im)),-1,1,-1,1,interpolate=TRUE)
  if (contour) for (l in contourLines(seq(-1,1,length.out=N),seq(-1,1,length.out=N),z[,N:1],levels=seq(lims[1],lims[2],length.out=6)[2:5])) g <- g + annotate("path",x=l$x,y=l$y,linewidth=.2,colour="white",alpha=.9)
  g <- g + annotate("path",x=cos(a),y=sin(a),linewidth=lw,colour=s$ink) + annotate("path",x=c(-.1,0,.1),y=c(.995,1.12,.995),linewidth=lw,colour=s$ink) +
    annotate("path",x=-1-.055*sin(seq(0,pi,length.out=30)),y=seq(-.16,.16,length.out=30),linewidth=lw,colour=s$ink) + annotate("path",x=1+.055*sin(seq(0,pi,length.out=30)),y=seq(-.16,.16,length.out=30),linewidth=lw,colour=s$ink) +
    annotate("point",x=e$x,y=e$y,size=if (small) .05 else .25,colour=s$ink)
  if (!is.null(ring)) { r <- e[e$name %in% ring,]; g <- g + annotate("point",x=r$x,y=r$y,shape=21,size=2.6,stroke=.55,colour="white",fill=NA) + annotate("text",x=r$x+c(-.17,.17,-.2)[match(r$name,c("C3","C4","CP1"))],y=r$y+c(.13,.13,-.14)[match(r$name,c("C3","C4","CP1"))],label=r$name,size=2.1,fontface="bold",colour=s$ink) }
  g + geom_point(data=data.frame(x=9,y=9,z=lims),aes(x,y,colour=z)) + scale_colour_gradientn(colours=ramp,limits=lims,breaks=brk,name=lab,guide=if (is.null(lab)) "none" else guide_colourbar(direction="horizontal",title.position="top",title.hjust=.5,barwidth=unit(58,"pt"),barheight=unit(3.5,"pt"),ticks=FALSE)) +
    coord_fixed(xlim=c(-1.08,1.08),ylim=c(-1.03,1.15),expand=FALSE) + labs(title=title,tag=tag,x=NULL,y=NULL) + th(s) +
    theme(axis.text=element_blank(),axis.line=element_blank(),axis.ticks=element_blank(),panel.grid.major.y=element_blank(),panel.grid=element_blank(),legend.position="bottom",legend.margin=margin(-7,0,0,0),plot.title=element_text(hjust=if (small) .5 else 0,margin=if (small) margin(0,0,1,0) else margin(1.5,0,2,11)))
}

## ================= figure 2 preview: rows aligned by muscle =================
T0 <- 75; LEN <- 20; ftr <- function(d) { d$muscle <- factor(d$muscle,MUS); d }
tr <- rd("paper/eeg_decoder/results/traces/P10_S05_traces.csv") |> filter(t>=T0,t<T0+LEN) |> group_by(muscle) |> mutate(sc=quantile(actual,.97),a=pmin(actual/sc,1.25),p=pred/sc) |> ungroup() |> mutate(t=t-T0) |> ftr()
ev <- rd("paper/eeg_decoder/results/traces/P10_S05_events.csv") |> pivot_wider(names_from=event,values_from=t) |> mutate(across(led_on:hand_stop,~.x-T0)) |> filter(led_on>-1,led_on<LEN)
ph <- bind_rows(transmute(ev,x0=hand_start,x1=lift_off,k="reach and grip"),transmute(ev,x0=lift_off,x1=replace,k="hold")) |> mutate(x0=pmax(x0,0),x1=pmin(x1,LEN)) |> filter(x1>x0)
row_th <- th(s) + theme(panel.spacing=unit(2.5,"pt"),panel.grid=element_blank(),strip.text=element_blank())
fa <- ggplot(tr,aes(t)) + geom_rect(data=ph,aes(xmin=x0,xmax=x1,ymin=0,ymax=1.3,fill=k),inherit.aes=FALSE) + scale_fill_manual(values=c(`reach and grip`=s$reach,hold=s$hold),breaks=c("reach and grip","hold"),name=NULL) +
  geom_area(aes(y=a),fill=s$rec) + geom_line(aes(y=a),colour=dark,linewidth=.18) + geom_ribbon(aes(ymin=0,ymax=p),fill=s$dec,alpha=.13) + geom_line(aes(y=p),colour=s$dec,linewidth=.6) + geom_vline(data=ev,aes(xintercept=led_on),linetype="22",linewidth=.3,colour=s$mute) +
  facet_grid(muscle~.,switch="y") + scale_x_continuous(expand=c(0,0),breaks=seq(0,20,5)) + scale_y_continuous(breaks=NULL,limits=c(0,1.3),expand=c(0,0)) + labs(x="Time (s)",y=NULL,tag="a",title="Example, test series") + row_th +
  theme(strip.text.y.left=element_text(angle=0,hjust=1,face="bold"),legend.position="top",legend.justification="right",legend.key.size=unit(6,"pt"),legend.margin=margin(-11,0,-5,0),axis.line.y=element_blank())
lk <- rd(file.path(SP,"locked.csv")) |> ftr()
fb <- ggplot(lk,aes(t)) + annotate("rect",xmin=-1.48,xmax=0,ymin=0,ymax=Inf,fill=s$reach) + annotate("rect",xmin=0,xmax=3.19,ymin=0,ymax=Inf,fill=s$hold) + geom_ribbon(aes(ymin=a-a_se,ymax=a+a_se),fill=dark,alpha=.35) + geom_line(aes(y=a),colour=dark,linewidth=.5) +
  geom_ribbon(aes(ymin=d-d_se,ymax=d+d_se),fill=s$dec,alpha=.25) + geom_line(aes(y=d),colour=s$dec,linewidth=.6) + facet_grid(muscle~.,scales="free_y") + scale_x_continuous(expand=c(0,0),breaks=c(-2,0,2,4)) + scale_y_continuous(breaks=NULL,expand=expansion(c(0,.06)),limits=c(0,NA)) +
  geom_text(data=ftr(data.frame(muscle="AD",t=c(4.95,2.0),y=c(.78,.12),l=c("recorded","decoded"),c=c("r","d"))),aes(t,y,label=l),hjust=c(1,.5),size=2,colour=c("#6F6A8C",s$dec),fontface="bold") + labs(x="From lift-off (s)",y=NULL,tag="b",title="Average of all lifts") + row_th + theme(axis.line.y=element_blank())
sr <- rd(paste0(TD,"strict_r.csv")) |> ftr(); mm <- sr |> group_by(muscle) |> summarise(r=mean(r),n=mean(E_r_shuffle_mean)); set.seed(4)
fc <- ggplot(sr,aes(r,0)) + geom_segment(data=mm,aes(x=n,xend=n,y=-.42,yend=.42),colour=s$null,linewidth=1.1) + geom_point(aes(y=rep(c(-.2,.12,-.05,.22),15)),shape=21,size=1.7,stroke=.3,fill=s$dec,colour="white",alpha=.9) + geom_segment(data=mm,aes(x=r,xend=r,y=-.42,yend=.42),linewidth=.8,colour=s$ink) +
  geom_text(data=mm,aes(x=r,y=.72,label=sprintf("%.2f",r)),size=2.1,fontface="bold",colour=s$ink) + facet_grid(muscle~.) + scale_x_continuous(limits=c(0,1),breaks=c(0,.5,1),expand=c(0,0)) + scale_y_continuous(breaks=NULL,limits=c(-.6,.95)) +
  geom_text(data=ftr(data.frame(muscle="AD",r=.28,l="shuffled EEG")),aes(r,.72,label=l),size=1.9,colour=s$mute) + labs(x="Correlation r",y=NULL,tag="c",title="All 12 participants") + row_th + theme(axis.line.y=element_blank(),panel.grid.major.x=element_line(colour=s$grid,linewidth=.35),plot.margin=margin(4,8,3,3))
ggsave(file.path(SP,"B2_prediction.png"), fa+fb+fc+plot_layout(widths=c(2.1,1,1)), width=174, height=82, units="mm", dpi=300, type="cairo", bg="white"); message("figure 2 preview")

## ================= figure 4 preview: inside the decoder =================
el <- rd(file.path(SP,"elec.csv")); top <- c("C3","CP1","C4")
stage <- function(title, sub, col, last=FALSE) ggplot() + annotation_custom(grid::roundrectGrob(r=unit(4,"pt"),gp=grid::gpar(fill=col,col=s$dec,lwd=.9)),xmin=.06,xmax=.94,ymin=.36,ymax=.64) + annotate("text",x=.5,y=.535,label=title,size=2.55,fontface="bold",colour=s$ink) + annotate("text",x=.5,y=.44,label=sub,size=1.95,colour=s$mute,lineheight=.9) +
  annotate("segment",x=.5,xend=.5,y=1,yend=.655,linewidth=.5,colour=s$dec,arrow=grid::arrow(length=unit(3.5,"pt"),type="closed")) + (if (last) annotate("segment",x=.5,xend=.5,y=.34,yend=.1,linewidth=.5,colour=s$dec,arrow=grid::arrow(length=unit(3.5,"pt"),type="closed")) else annotate("segment",x=.5,xend=.5,y=.35,yend=0,linewidth=.5,colour=s$dec)) +
  coord_cartesian(xlim=c(0,1),ylim=c(0,1),expand=FALSE) + theme_void() + (if (last) annotate("text",x=.5,y=.04,label="muscle activity",size=2.2,colour=s$ink))
h1 <- head_plot(el$name,el$att,c(2.2,5.8),ring=top,title="Decoder attention",tag="a",lab="share per electrode (%)",brk=c(2.2,4,5.8))
h2 <- head_plot(el$name,el$erd,c(8,42),ramp=warm,ring=top,title="Beta power drop",tag="b",lab="desynchronisation (%)",brk=c(10,25,40))
lb <- el |> filter(name %in% c("C3","CP1","C4","F7","PO10"))
h3 <- ggplot(el,aes(erd,att)) + geom_hline(yintercept=100/32,linewidth=.25,linetype="11",colour=s$ink) + annotate("text",x=44.5,y=100/32,label="even share",hjust=1,vjust=1.5,size=1.9,colour=s$mute) + geom_segment(aes(xend=erd,y=att-att_se,yend=att+att_se,colour=group),linewidth=.3,alpha=.55) + geom_point(aes(fill=group),shape=21,size=2,stroke=.3,colour="white") +
  geom_text(data=lb,aes(label=name),size=2,hjust=ifelse(lb$name %in% top,1.35,.5),vjust=ifelse(lb$name %in% top,.5,-1.5),colour=s$ink) + scale_fill_manual(values=GRP,name=NULL,breaks=names(GRP)) + scale_colour_manual(values=GRP,guide="none") + scale_x_continuous(limits=c(5,45),breaks=c(10,25,40)) + scale_y_continuous(limits=c(1.8,6.5),breaks=c(2,4,6)) +
  labs(x="Beta power drop (%)",y="Attention (%)",tag="c",title="Each electrode") + th(s) + theme(legend.position="top",legend.justification="left",legend.key.size=unit(5,"pt"),legend.margin=margin(-4,0,-6,0))
ord <- el |> mutate(group=factor(group,c("edge","other","sensorimotor"))) |> arrange(group,att) |> pull(name); te <- rd(file.path(SP,"te.csv")) |> filter(abs(t)>.1) |> mutate(y=match(name,ord)); ng <- table(factor(el$group,c("edge","other","sensorimotor")))
st <- data.frame(y0=c(.5,13.5,21.5),y1=c(13.5,21.5,32.5),g=c("edge","other","sensorimotor"))
h4 <- ggplot(te,aes(t,y)) + geom_tile(aes(fill=v),width=.105,height=1) + scale_fill_gradientn(colours=s$ramp,limits=c(1.8,6.6),oob=scales::squish,breaks=c(2,4,6),name="share (%)",guide=guide_colourbar(barwidth=unit(3.5,"pt"),barheight=unit(34,"pt"),ticks=FALSE)) +
  geom_rect(data=st,aes(xmin=-4.22,xmax=-4.08,ymin=y0+.12,ymax=y1-.12),fill=GRP[st$g],inherit.aes=FALSE) + geom_hline(yintercept=c(13.5,21.5),colour="white",linewidth=.7) + geom_vline(xintercept=0,linetype="22",linewidth=.3,colour=s$ink) +
  geom_segment(data=data.frame(y=match(top,ord),y2=c(32.6,30,27.4)),aes(x=4.03,xend=4.2,y=y,yend=y2),linewidth=.25,colour=s$mute,inherit.aes=FALSE) + geom_text(data=data.frame(y=c(32.6,30,27.4),l=top),aes(x=4.24,y=y,label=l),hjust=0,size=1.9,fontface="bold",colour=s$ink,inherit.aes=FALSE) + scale_x_continuous(breaks=seq(-4,4,2),expand=c(0,0)) + scale_y_continuous(breaks=c(7,17.5,27),labels=c("edge","other","sensori-\nmotor"),expand=c(0,0)) +
  coord_cartesian(xlim=c(-4.22,4),clip="off") + labs(x="Time from lift-off (s)",y=NULL,tag="d",title="C3, CP1 and C4 lead throughout the 8 s window") + th(s) + theme(axis.line.y=element_blank(),axis.ticks.y=element_blank(),panel.grid.major.y=element_blank(),legend.box.margin=margin(0,0,0,12))
mg <- rd(file.path(SP,"mgraph.csv")) |> mutate(v=ifelse(to==from,NA,v)) |> group_by(to) |> mutate(v=100*v/sum(v,na.rm=TRUE)) |> ungroup() |> mutate(to=factor(to,rev(MUS)),from=factor(from,MUS))
h5 <- ggplot(mg,aes(from,to,fill=v)) + geom_tile(colour="white",linewidth=1) + geom_text(data=~filter(.x,!is.na(v)),aes(label=round(v),colour=v>30),size=2) + scale_fill_gradientn(colours=s$ramp,limits=c(0,50),na.value="#F4F4F7",guide="none") + scale_colour_manual(values=c(s$ink,"white"),guide="none") + scale_x_discrete(expand=c(0,0)) + scale_y_discrete(expand=c(0,0)) + coord_fixed() +
  labs(x="share from each other muscle (%)",y=NULL,tag="e",title="Between muscles") + th(s) + theme(axis.line=element_blank(),axis.ticks=element_blank(),panel.grid.major.y=element_blank(),panel.grid=element_blank())
mh <- rd(file.path(SP,"muscle_maps.csv")); heads <- lapply(seq_along(MUS),function(i) head_plot(mh$name,mh[[MUS[i]]],c(2.2,5.8),title=MUS[i],small=TRUE,lw=.35)); 
spine <- { box <- function(y,t1,t2) list(annotation_custom(grid::roundrectGrob(r=unit(4,"pt"),gp=grid::gpar(fill=s$hold,col=s$dec,lwd=.9)),xmin=.03,xmax=.97,ymin=y-.055,ymax=y+.055), annotate("text",x=.5,y=y+.022,label=t1,size=2.5,fontface="bold",colour=s$ink), annotate("text",x=.5,y=y-.02,label=t2,size=1.9,colour=s$mute,lineheight=.9))
  arr <- function(y0,y1) annotate("segment",x=.5,xend=.5,y=y0,yend=y1,linewidth=.55,colour=s$dec,arrow=grid::arrow(length=unit(3.8,"pt"),type="closed"))
  ggplot() + arr(.955,.882) + arr(.768,.542) + arr(.428,.197) + arr(.083,.03) + box(.825,"Electrode graph","32 electrodes,\n4 bands") + box(.485,"Time attention","8 s of EEG") + box(.14,"Muscle graph","5 muscles") +
    annotate("text",x=.5,y=.975,label="EEG",size=2.4,fontface="bold",colour=s$ink) + annotate("text",x=.5,y=.012,label="muscle activity",size=2.3,fontface="bold",colour=s$ink) + coord_cartesian(xlim=c(0,1),ylim=c(0,1),expand=FALSE,clip="off") + theme_void() + theme(plot.margin=margin(4,2,4,4)) }
hf <- wrap_plots(heads,nrow=1)
row1 <- wrap_elements(full=h1)+wrap_elements(full=h2)+wrap_elements(full=h3)+plot_layout(widths=c(1,1,1.22))
row3 <- wrap_elements(full=h5)+(wrap_elements(panel=hf)+labs(tag="f",title="Every muscle draws on the same electrodes")+theme(plot.title=element_text(size=7.4,family="Arial",colour=s$ink,margin=margin(1.5,0,0,11)),plot.title.position="plot",plot.tag=element_text(face="bold",size=9.5,colour=s$ink,family="Arial"),plot.tag.position=c(.004,.998),plot.margin=margin(4,0,0,0)))+plot_layout(widths=c(1,2.55))
right <- wrap_elements(full=row1)/wrap_elements(full=h4)/wrap_elements(full=row3)+plot_layout(heights=c(1.08,1,.8))
fig <- wrap_elements(full=spine)+wrap_elements(full=right)+plot_layout(widths=c(.17,1))
ggsave(file.path(SP,"B2_inside_decoder.png"), fig, width=174, height=158, units="mm", dpi=300, type="cairo", bg="white"); message("figure 4 preview")
