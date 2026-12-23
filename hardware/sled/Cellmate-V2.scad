// Cellmate V2 | mm | hook at +Y, rear at Y=0
part="sled"; // sled, pair, sample
W=100; D=80; t=2.4;
bay=13.6; rib=1.6; depth=21.6;
pilot=2.2; rise=5;
pitch=bay+rib;
$fn=48;
module slot(x,y,l,w,angle=0){
 translate([x,y,-1]) rotate([0,0,angle]) hull()
 for(i=[-1,1])translate([i*(l-w)/2,0,0]) cylinder(d=w,h=t+2);
}
module rack(n){
 cube([n*pitch+rib,rib,4.2]);
 for(i=[0:n])translate([i*pitch,0,0])cube([rib,depth+rib,4.2]);
}
// Viewed from rear. Side cord +X, rear power -Y.
module posts() {for(x=[11.5,69.5],y=[6.5,29.5])translate([x,y,t])children();}
if(part=="sled"){
difference(){
union(){
 linear_extrude(t) translate([4,4]) offset(r=4) square([W-8,D-8]);
 translate([26,56,t-.2])rack(4);
 posts()translate([0,0,-.2])cylinder(d=6,h=rise+.2);
 // Low guides for jacket only
 for(x=[.5,6.5],y=[3,23])translate([x,y,t-.2])cube([1.2,8,3.2]);
 for(y=[41,49])translate([79,y,t-.2])cube([8,1.4,3.2]);
}
posts()translate([0,0,-1])cylinder(d=pilot,h=rise+2);
slot(6.4,16,5,2.4,90); // wrap around left edge
for(y=[41,50])slot(93,y,5,2.6);
for(y=[36.8,53.6])slot(57,y,5,2.4);
for(x=[20:6:62])slot(x,18,17,3,90);
}
}else{
 n=part=="pair"?2:1;
 cube([pitch*n+rib,depth+rib,1.6]);
 translate([0,0,1.4])rack(n);
}
