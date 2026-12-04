#!/bin/bash

set -x

ipset save > /root/ipset.save
# iptables-save > /root/iptables.save
# f2b-: fail2ban restores its own bans from its DB; k8s/podman rules (nfacct!) break the atomic restore at boot.
iptables-save | egrep -iv '(kubernetes|flannel|KUBE-|CNI|NETAVARK|f2b-)' > /root/iptables.save
ip6tables-save | egrep -iv '(kubernetes|flannel|KUBE-|CNI|NETAVARK|f2b-)' > /root/ip6tables.save

