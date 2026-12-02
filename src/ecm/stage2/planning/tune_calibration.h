#pragma once

#include "tune_portable.h"

namespace ecm_stage2::tune::portable {
// Local planning sees the measurements immediately. Publication replays only
// new rows, so a concurrent writer cannot lose samples and an earlier snapshot
// cannot be counted twice. Condition numbers are local to each snapshot.
class Calibration {
    enum class Table { Engine, Ntt, Stage1, Pm1 };
    struct Update { Table table; Fields row; bool fresh; };
    std::vector<Update> pending_;
    Fields metadata_;

    static bool apply(Profile &target,Table table,Fields row,bool fresh) {
        switch(table) {
        case Table::Engine:return target.update(std::move(row),10,fresh);
        case Table::Ntt:return target.update_ntt(std::move(row),fresh);
        case Table::Stage1:target.update_stage1_ntt(std::move(row));return true;
        case Table::Pm1:target.update_pm1(std::move(row));return true;
        }
        return false;
    }
    bool add(Table table,Fields row,bool fresh) {
        if(!apply(profile,table,row,fresh))return false;
        pending_.push_back({table,std::move(row),fresh});
        return true;
    }

public:
    Profile profile;
    explicit Calibration(Profile starting):profile(std::move(starting)) {}
    bool observe(Fields row) {return add(Table::Engine,std::move(row),true);}
    void observe_ntt(Fields row) {add(Table::Ntt,std::move(row),true);}
    void import_components(const Profile &source) {
        const auto import=[&](Table table,const auto &rows) {
            for(auto row:rows) {
                row["condition"]=std::to_string(profile.condition(source.conditions.at(uint(row,"condition"))));
                add(table,std::move(row),false);
            }
        };
        import(Table::Ntt,source.ntt);
        import(Table::Stage1,source.stage1_ntt);
        import(Table::Pm1,source.pm1_stage1);
    }
    void metadata(const char *key,std::string value) {
        profile.metadata[key]=value;
        metadata_[key]=std::move(value);
    }
    void merge_into(Profile &latest) const {
        std::map<Word,Word> conditions;
        for(const auto &[id,fields]:profile.conditions)conditions.emplace(id,latest.condition(fields));
        for(const auto &[table,sample,fresh]:pending_) {
            auto row=sample;
            row["condition"]=std::to_string(conditions.at(uint(row,"condition")));
            apply(latest,table,std::move(row),fresh);
        }
        for(const auto &[key,value]:metadata_)latest.metadata[key]=value;
    }
    void clear_pending() {
        pending_.clear();
        metadata_.clear();
    }
};
} // namespace ecm_stage2::tune::portable
