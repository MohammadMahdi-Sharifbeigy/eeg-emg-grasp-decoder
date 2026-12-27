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
  plot.tag=element_text(face="bold", size=9.5, colour=s$ink, hjust=0, vjust=1, margin=margin(0,0,0,0)), plot.tag.position=c(0.004,0.998), plot.title=element_text(face="bold", size=7.6, colour=s$ink, margin=margin(1.5,0,4,11)), plot.title.position="plot",
  plot.margin=margin(4,5,3,3))

## ---- traces -----------------------------------------------------------------
T0 <- 75; LEN <- 20
tr <- rd("paper/eeg_decoder/results/traces/P10_S05_traces.csv") |> filter(t>=T0, t<T0+LEN) |> group_by(muscle) |> mutate(sc=quantile(actual,.97), a=pmin(actual/sc,1.25), p=pred/sc) |> ungroup() |> mutate(t=t-T0, muscle=factor(muscle,MUS))
ev <- rd("paper/eeg_decoder/results/traces/P10_S05_events.csv") |> pivot_wider(names_from=event, values_from=t) |> mutate(across(led_on:hand_stop, ~.x-T0)) |> filter(led_on>-1, led_on<LEN)
traces <- function(s) {
  g <- ggplot(tr, aes(t))
  ph <- bind_rows(transmute(ev,x0=hand_start,x1=lift_off,k="reach and grip"), transmute(ev,x0=lift_off,x1=replace,k="hold")) |> mutate(x0=pmax(x0,0),x1=pmin(x1,LEN)) |> filter(x1>x0)
  if (!is.na(s$reach)) g <- g + geom_rect(data=ph, aes(xmin=x0,xmax=x1,ymin=0,ymax=1.3,fill=k), inherit.aes=FALSE) + scale_fill_manual(values=c(`reach and grip`=s$reach, hold=s$hold), breaks=c("reach and grip","hold"), name=NULL)
  g <- g + geom_area(aes(y=a), fill=s$rec, colour=NA) + geom_line(aes(y=a), colour=colorspace_dark(s$rec), linewidth=.18)
  if (s$name!="A") g <- g + geom_ribbon(aes(ymin=0,ymax=p), fill=s$dec, alpha=.13)
  g + geom_line(aes(y=p), colour=s$dec, linewidth=.6) + geom_vline(data=ev, aes(xintercept=led_on), linetype="22", linewidth=.3, colour=s$mute) +
    facet_grid(muscle~., switch="y") + scale_x_continuous(expand=c(0,0), breaks=seq(0,20,5)) + scale_y_continuous(breaks=NULL, limits=c(0,1.3), expand=c(0,0)) +
    labs(x="Time (s)", y=NULL, tag="a", title="Recorded (shaded) and decoded (line) envelope") + th(s) +
    theme(strip.text.y.left=element_text(angle=0, hjust=1), panel.spacing=unit(if (s$name=="C") 2.5 else 1.5,"pt"), legend.position=if (is.na(s$reach)) "none" else "top", legend.justification="right",
          legend.key.size=unit(6,"pt"), legend.margin=margin(-11,0,-5,0), panel.grid=element_blank(), axis.line.y=element_blank())
}
colorspace_dark <- function(h,f=.72) { x <- col2rgb(h)*f; rgb(x[1],x[2],x[3],maxColorValue=255) }

## ---- participants --------------------------------------------------------------
sr <- rd(paste0(TD,"strict_r.csv")) |> group_by(subject) |> summarise(null=mean(E_r_shuffle_mean))
tk <- rd(paste0(TD,"tracks.csv")) |> filter(protocol=="whole") |> left_join(sr, by="subject") |> select(subject,null,cue,decoder,event) |> pivot_longer(-subject)
LAB <- c(null="Shuffled\nEEG", cue="Cue\ntiming", decoder="EEG\ndecoder", event="Event\ntiming"); tk$x <- match(tk$name, names(LAB))
people <- function(s) {
  col <- c(null=s$null, cue=s$cue, decoder=s$dec, event=s$event); m <- tk |> group_by(name,x) |> summarise(v=mean(value), .groups="drop")
  off <- if (s$violin) .1 else 0
  g <- ggplot(tk, aes(x+off, value))
  if (s$violin) { v <- tk |> group_by(name,x) |> reframe({d <- density(value, bw=.035, from=min(value)-.05, to=max(value)+.05); tibble(y=d$y/max(d$y)*.3, z=d$x)})
    g <- g + geom_polygon(data=v |> group_by(name,x) |> reframe(px=c(x[1]-.06-y, rep(x[1]-.06,length(y))), py=c(z,rev(z))), aes(px,py,group=name,fill=name), alpha=.35, inherit.aes=FALSE) }
  g + geom_line(aes(group=subject), colour=s$mute, alpha=.28, linewidth=.25) + geom_point(aes(fill=name), shape=21, size=if (s$name=="C") 2 else 1.7, stroke=.3, colour=s$panel) +
    geom_segment(data=m, aes(x=x+off-.17,xend=x+off+.17,y=v,yend=v), linewidth=.8, colour=s$ink, lineend="round") +
    geom_label(data=m, aes(x=x+off+.17,y=v+.028,label=sprintf("%.2f",v)), hjust=0, size=2.15, fontface="bold", colour=s$ink, fill=s$panel, alpha=.8, border.colour=NA, label.padding=unit(.6,"pt")) +
    scale_fill_manual(values=col, guide="none") + scale_x_continuous(breaks=1:4+off, labels=LAB, limits=c(.55,4.65), expand=c(0,0)) + scale_y_continuous(limits=c(0,1), breaks=seq(0,1,.25), expand=c(0,0)) +
    labs(x=NULL, y="Correlation r", tag="b", title="Each dot is one participant") + th(s)
}

## ---- attention over time with pinned scalp maps ---------------------------------
xy <- rd(paste0(TD,"electrode_xy.csv")); hd <- rd(file.path(SP,"heads.csv")) |> left_join(xy, by="name"); tm <- rd(file.path(SP,"time.csv")) |> mutate(side=t>0) |> filter(abs(t)>.1); N <- 140
gr <- expand.grid(x=seq(-1,1,length.out=N), y=seq(1,-1,length.out=N)); inside <- gr$x^2+gr$y^2<=1
surf <- lapply(split(hd,hd$centre), function(d) { f <- gam(v~s(x,y,k=30,bs="tp"), data=d, sp=.002); z <- predict(f,gr); z[!inside] <- NA; matrix(z,N,N) })
lims <- c(2.2,5.2)
attention <- function(s) {
  XW <- 8; YMAX <- 4.3; ar <- .5; dy <- function(r) r*(YMAX/XW)/ar; R <- .82; cy <- 3.3; pal <- colorRampPalette(s$ramp)(256); cx <- c(-3.05,-1.05,.95,2.95); ct <- as.numeric(names(surf))
  g <- ggplot(tm, aes(t,m)); th0 <- seq(0,2*pi,length.out=120)
  if (!is.na(s$hold)) g <- g + annotate("rect",xmin=-1.48,xmax=0,ymin=0,ymax=2,fill=s$reach) + annotate("rect",xmin=0,xmax=min(4,3.19),ymin=0,ymax=2,fill=s$hold)
  g <- g + geom_ribbon(aes(ymin=0,ymax=m,group=side), fill=s$dec, alpha=if (s$name=="A") .10 else .16) + geom_ribbon(aes(ymin=m-se,ymax=m+se,group=side), fill=s$dec, alpha=.28) + geom_line(aes(group=side),colour=s$dec, linewidth=.7) + annotate("segment",x=-4,xend=4,y=1.25,yend=1.25,linewidth=.25,linetype="11",colour=s$ink) + annotate("text",x=3.95,y=1.25,label="even share",hjust=1,vjust=-.5,size=1.9,colour=s$mute) +
    annotate("segment",x=0,xend=0,y=0,yend=2,linetype="22",linewidth=.3,colour=s$mute)
  for (i in seq_along(surf)) {
    z <- surf[[i]]; k <- pmin(pmax((z-lims[1])/diff(lims),0),1); im <- matrix(pal[1+round(k*255)],N,N); im[is.na(z)] <- NA
    g <- g + annotation_raster(as.raster(t(im)), cx[i]-R, cx[i]+R, cy-dy(R), cy+dy(R), interpolate=TRUE)
    if (s$contour) { cl <- contourLines(seq(-1,1,length.out=N), seq(-1,1,length.out=N), z[,N:1], levels=c(3,3.6,4.2,4.8)); for (l in cl) g <- g + annotate("path",x=cx[i]+R*l$x,y=cy+dy(R)*l$y,linewidth=.18,colour="white",alpha=.9) }
    e <- subset(hd, centre==ct[i]); y0 <- approx(tm$t,tm$m,ct[i])$y
    g <- g + annotate("path",x=cx[i]+R*cos(th0),y=cy+dy(R)*sin(th0),linewidth=.45,colour=s$ink) + annotate("path",x=cx[i]+R*c(-.1,0,.1),y=cy+dy(R)*c(.995,1.13,.995),linewidth=.45,colour=s$ink) +
      annotate("point",x=cx[i]+R*e$x,y=cy+dy(R)*e$y,size=.12,colour=s$ink) + annotate("segment",x=cx[i],xend=ct[i],y=cy-dy(R)-.05,yend=y0+.07,linewidth=.25,colour=s$mute) + annotate("point",x=ct[i],y=y0,size=1.1,colour=s$ink)
  }
  g + geom_point(data=data.frame(t=0,m=-9,z=lims), aes(colour=z)) + scale_colour_gradientn(colours=s$ramp, limits=lims, breaks=c(2.2,3.7,5.2), name="Attention per\nelectrode (%)", guide=guide_colourbar(barwidth=unit(4,"pt"),barheight=unit(38,"pt"),ticks=FALSE)) +
    scale_x_continuous(limits=c(-4,4),expand=c(0,0),breaks=seq(-4,4,2)) + scale_y_continuous(breaks=c(0,1,2)) + coord_cartesian(ylim=c(0,YMAX),expand=FALSE,clip="off") +
    labs(x="Time from lift-off (s)", y="Attention (% per 0.1 s)", tag="c", title="Where and when the decoder looks") + th(s) +
    theme(aspect.ratio=ar, panel.grid=element_blank(), panel.background=element_rect(fill=if (s$name=="C") s$bg else s$panel,colour=NA), axis.title.y=element_text(hjust=.06), legend.position="right", legend.margin=margin(0,0,0,-2))
}

## ---- participant x muscle ----------------------------------------------------------
hm <- rd(paste0(TD,"strict_r.csv")) |> mutate(muscle=factor(muscle,MUS)); ord <- hm |> group_by(subject) |> summarise(r=mean(r)) |> arrange(r) |> pull(subject); hm$subject <- factor(hm$subject, ord)
grid_r <- function(s) ggplot(hm, aes(muscle,subject,fill=r)) + geom_tile(colour=s$bg, linewidth=if (s$name=="A") .5 else 1.1) + geom_text(aes(label=sub("^0","",sprintf("%.2f",r)), colour=r>.62), size=1.9) +
  scale_fill_gradientn(colours=s$ramp, limits=c(.15,.92), breaks=c(.2,.5,.8), name="r", guide=guide_colourbar(barwidth=unit(4,"pt"),barheight=unit(38,"pt"),ticks=FALSE)) + scale_colour_manual(values=c(s$ink,"white"),guide="none") +
  scale_x_discrete(expand=c(0,0),position="top") + scale_y_discrete(expand=c(0,0)) + labs(x=NULL,y=NULL,tag="d",title="Accuracy per participant and muscle") + th(s) + theme(axis.line=element_blank(),axis.ticks=element_blank(),panel.grid=element_blank(),axis.text.x=element_text(face="bold",colour=s$ink))

for (s in S) {
  fig <- (free(traces(s)) + people(s) + plot_layout(widths=c(1.65,1))) / (attention(s) + grid_r(s) + plot_layout(widths=c(1.65,1))) + plot_layout(heights=c(1,1.02)) & theme(plot.background=element_rect(fill=s$bg,colour=NA))
  ggsave(file.path(SP,paste0("style_",s$name,".png")), fig, width=174, height=128, units="mm", dpi=300, type="cairo", bg=s$bg)
  message("drawn ", s$name)
}
